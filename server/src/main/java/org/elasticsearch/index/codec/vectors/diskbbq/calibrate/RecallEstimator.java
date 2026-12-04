/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.diskbbq.calibrate;

import org.apache.lucene.index.FloatVectorValues;
import org.elasticsearch.simdvec.ESVectorUtil;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Predicts the recall of a quantizer without quantizing the corpus: Algorithm 2 of "Configuring Project-then-Quantize
 * Embedding Compression", with the codebook entering through a {@link CodebookProfile} and the quantizer through
 * {@link DistortionRateQuantizer}.
 * <p>
 * For each sample query the candidates that can reach the top after compression are the ones with the highest exact
 * scores, its {@link Pool}. Their compressed scores are drawn from the law of the paper's Lemma 3,
 * {@code centroidScore + residualNorm * (queryAlongDirection * alongDirection + queryOrthogonalNorm * orthogonalNorm *
 * sphereCoordinate)}, with the pair {@code (alongDirection, orthogonalNorm)} drawn from the codebook's
 * {@link CodebookProfile} and {@code sphereCoordinate} one coordinate of a uniform point of the sphere, and, if the query is
 * quantized, an independent term for the error of the query. The share of the true nearest neighbors among the top
 * {@code oversamplingFactor * k} compressed scores is the recall after reranking.
 * <p>
 * The estimate is only to be trusted when the quantizer's rotation passes {@link IsotropyCheck}. It assumes candidates'
 * errors are independent and ignores candidates outside the pool, which can only make it optimistic.
 */
public final class RecallEstimator {

    public static final int DEFAULT_DRAWS = 32;

    private RecallEstimator() {}

    /**
     * The candidates of one query, in no particular order.
     *
     * @param centroidScore {@code <query, centroid>} of each candidate's posting list, exact
     * @param residualNorm the norm of each candidate's residual (its vector minus its centroid)
     * @param queryAlongDirection the component of the latent query along the latent direction of the candidate
     * @param queryOrthogonalNorm the norm of the rest of the latent query
     * @param isTrue whether the candidate is among the true nearest neighbors of the query in the whole corpus
     * @param queryError the norm of the quantization error of the query for the candidate's posting list, or {@code null}
     *                   when the query is not quantized
     */
    public record Pool(
        float[] centroidScore,
        float[] residualNorm,
        float[] queryAlongDirection,
        float[] queryOrthogonalNorm,
        boolean[] isTrue,
        float[] queryError
    ) {
        public int size() {
            return residualNorm.length;
        }
    }

    /**
     * Builds the pools from exact scores, which is the estimator's only pass over the corpus.
     * <p>
     * The corpus is read, never copied: every sampled vector is read once for the scan, which scores it against all
     * the queries, and once more if it lands in a pool. Only the queries, a few hundred at most, are held on heap.
     *
     * @param corpus the corpus sample, its landmarks and the landmark of each sampled vector
     * @param queries the vectors that hold the sample queries, and {@code queryOrdinals} the ones to use
     * @param k the number of nearest neighbors that count
     * @param poolSize how many candidates, with the highest exact scores, to keep per query
     * @param visitedClusters for an IVF search, which clusters each query visits (the pool then holds what they contain,
     *                        and true neighbors outside them are misses), or {@code null} for an exhaustive scan
     * @param quantizedQuery whether to include the error of quantizing each query for each candidate's posting list
     */
    public static List<Pool> pools(
        DistortionRateQuantizer quantizer,
        ClusteredSample corpus,
        FloatVectorValues queries,
        int[] queryOrdinals,
        int k,
        int poolSize,
        boolean[][] visitedClusters,
        boolean quantizedQuery
    ) throws IOException {
        int queryCount = queryOrdinals.length;
        int dimension = corpus.dimension();
        // the queries as one row-major matrix, so that a document is scored against all of them with one matrix-vector product
        float[] queryMatrix = new float[queryCount * dimension];
        float[][] projectedQueries = new float[queryCount][];
        double[] projectedQuerySquaredNorms = new double[queryCount];
        for (int queryIndex = 0; queryIndex < queryCount; queryIndex++) {
            float[] query = queries.vectorValue(queryOrdinals[queryIndex]);
            System.arraycopy(query, 0, queryMatrix, queryIndex * dimension, dimension);
            projectedQueries[queryIndex] = quantizer.project(query);
            projectedQuerySquaredNorms[queryIndex] = ESVectorUtil.dotProduct(projectedQueries[queryIndex], projectedQueries[queryIndex]);
        }
        Top[] trueNeighbors = new Top[queryCount];
        Top[] candidates = new Top[queryCount];
        for (int queryIndex = 0; queryIndex < queryCount; queryIndex++) {
            trueNeighbors[queryIndex] = new Top(k);
            candidates[queryIndex] = new Top(poolSize);
        }
        // one read of each sampled vector, scored against every query
        float[] scores = new float[queryCount];
        for (int sampleIndex = 0; sampleIndex < corpus.size(); sampleIndex++) {
            ESVectorUtil.matrixVectorMultiply(queryMatrix, queryCount, dimension, corpus.vector(sampleIndex), scores);
            for (int queryIndex = 0; queryIndex < queryCount; queryIndex++) {
                float score = scores[queryIndex];
                trueNeighbors[queryIndex].offer(score, sampleIndex);
                if (visitedClusters == null || visitedClusters[queryIndex][corpus.assignment()[sampleIndex]]) {
                    candidates[queryIndex].offer(score, sampleIndex);
                }
            }
        }
        List<Pool> pools = new ArrayList<>(queryCount);
        float[] query = new float[dimension];
        float[] residual = new float[dimension];
        float[] latentResidual = new float[quantizer.latentDimension()];
        for (int queryIndex = 0; queryIndex < queryCount; queryIndex++) {
            int[] candidateIds = candidates[queryIndex].ids();
            int candidateCount = candidateIds.length;
            float[] centroidScore = new float[candidateCount];
            float[] residualNorm = new float[candidateCount];
            float[] queryAlongDirection = new float[candidateCount];
            float[] queryOrthogonalNorm = new float[candidateCount];
            boolean[] isTrue = new boolean[candidateCount];
            float[] queryError = quantizedQuery ? new float[candidateCount] : null;
            Map<Integer, Float> errorsByCluster = new HashMap<>();
            int[] trueNeighborIds = trueNeighbors[queryIndex].ids();
            System.arraycopy(queryMatrix, queryIndex * dimension, query, 0, dimension);
            for (int candidate = 0; candidate < candidateCount; candidate++) {
                int sampleIndex = candidateIds[candidate];
                float[] centroid = corpus.centroid(sampleIndex);
                centroidScore[candidate] = ESVectorUtil.dotProduct(query, centroid);
                System.arraycopy(corpus.vector(sampleIndex), 0, residual, 0, dimension);
                ESVectorUtil.linearCombination(-1f, centroid, 1f, residual);
                residualNorm[candidate] = (float) Math.sqrt(ESVectorUtil.dotProduct(residual, residual));
                if (residualNorm[candidate] > 0) {
                    // the component along the latent direction does not depend on its scale, so the residual is not normalized
                    quantizer.project(residual, latentResidual);
                    double retainedNorm = Math.sqrt(ESVectorUtil.dotProduct(latentResidual, latentResidual));
                    if (retainedNorm > 0) {
                        queryAlongDirection[candidate] = (float) (ESVectorUtil.dotProduct(projectedQueries[queryIndex], latentResidual)
                            / retainedNorm);
                    }
                }
                queryOrthogonalNorm[candidate] = (float) Math.sqrt(
                    Math.max(
                        0,
                        projectedQuerySquaredNorms[queryIndex] - (double) queryAlongDirection[candidate] * queryAlongDirection[candidate]
                    )
                );
                for (int trueNeighborId : trueNeighborIds) {
                    if (trueNeighborId == sampleIndex) {
                        isTrue[candidate] = true;
                    }
                }
                if (quantizedQuery) {
                    int cluster = corpus.assignment()[sampleIndex];
                    Float known = errorsByCluster.get(cluster);
                    if (known == null) {
                        known = (float) quantizer.queryError(query, corpus.centroids().centroid(cluster));
                        errorsByCluster.put(cluster, known);
                    }
                    queryError[candidate] = known;
                }
            }
            pools.add(new Pool(centroidScore, residualNorm, queryAlongDirection, queryOrthogonalNorm, isTrue, queryError));
        }
        return pools;
    }

    /**
     * Estimates recall@k after reranking the top {@code oversamplingFactor * k} compressed candidates.
     *
     * @param oversamplingFactors the oversampling factors to estimate for
     * @param latentDimension {@link DistortionRateQuantizer#latentDimension()}
     * @return the estimated recall for each of the {@code oversamplingFactors}, averaged over the pools and {@code draws} draws
     */
    public static double[] estimate(
        CodebookProfile profile,
        List<Pool> pools,
        int[] oversamplingFactors,
        int k,
        int latentDimension,
        int draws,
        long seed
    ) {
        double[] recall = new double[oversamplingFactors.length];
        double sqrtDegreesOfFreedom = Math.sqrt(latentDimension - 1.0);
        for (int poolIndex = 0; poolIndex < pools.size(); poolIndex++) {
            Pool pool = pools.get(poolIndex);
            Random random = new Random(seed + poolIndex);
            int candidateCount = pool.size();
            long[] rankKeys = new long[candidateCount];
            double[] hits = new double[oversamplingFactors.length];
            for (int draw = 0; draw < draws; draw++) {
                for (int candidate = 0; candidate < candidateCount; candidate++) {
                    int profileIndex = random.nextInt(profile.size());
                    double alongDirection = profile.alongDirection()[profileIndex];
                    double orthogonalNorm = profile.orthogonalNorm()[profileIndex];
                    // one coordinate of a uniform point of the sphere
                    double sphereCoordinate = random.nextGaussian() / sqrtDegreesOfFreedom;
                    double residualNorm = pool.residualNorm()[candidate];
                    double score = pool.centroidScore()[candidate] + residualNorm * (pool.queryAlongDirection()[candidate] * alongDirection
                        + pool.queryOrthogonalNorm()[candidate] * orthogonalNorm * sphereCoordinate);
                    if (pool.queryError() != null) {
                        double reconstructionNorm = Math.sqrt(alongDirection * alongDirection + orthogonalNorm * orthogonalNorm);
                        score += residualNorm * reconstructionNorm * pool.queryError()[candidate] / Math.sqrt(latentDimension) * random
                            .nextGaussian();
                    }
                    rankKeys[candidate] = rankKey((float) score, candidate);
                }
                Arrays.sort(rankKeys);
                for (int factorIndex = 0; factorIndex < oversamplingFactors.length; factorIndex++) {
                    int limit = Math.min(oversamplingFactors[factorIndex] * k, candidateCount);
                    for (int rank = 0; rank < limit; rank++) {
                        if (pool.isTrue()[(int) rankKeys[rank]]) {
                            hits[factorIndex]++;
                        }
                    }
                }
            }
            for (int factorIndex = 0; factorIndex < oversamplingFactors.length; factorIndex++) {
                recall[factorIndex] += hits[factorIndex] / (draws * (double) k);
            }
        }
        for (int factorIndex = 0; factorIndex < oversamplingFactors.length; factorIndex++) {
            recall[factorIndex] /= pools.size();
        }
        return recall;
    }

    /** A key that sorts ascending from the highest score to the lowest, and carries {@code index} in its low bits. */
    private static long rankKey(float score, int index) {
        int bits = Float.floatToIntBits(score);
        int sortable = bits >= 0 ? bits : bits ^ 0x7FFFFFFF;
        return ((long) ~sortable << 32) | index;
    }

    /** The best {@code capacity} scores seen with their ids, which is a tiny pool of candidates next to a corpus. */
    private static final class Top {
        private final float[] scores;
        private final int[] ids;
        private int size;
        private int minAt;

        Top(int capacity) {
            scores = new float[capacity];
            ids = new int[capacity];
        }

        void offer(float score, int id) {
            if (size < scores.length) {
                scores[size] = score;
                ids[size++] = id;
                if (size == scores.length) {
                    findMin();
                }
            } else if (score > scores[minAt]) {
                scores[minAt] = score;
                ids[minAt] = id;
                findMin();
            }
        }

        private void findMin() {
            minAt = 0;
            for (int i = 1; i < size; i++) {
                if (scores[i] < scores[minAt]) {
                    minAt = i;
                }
            }
        }

        /** The ids, most similar first. */
        int[] ids() {
            long[] keys = new long[size];
            for (int i = 0; i < size; i++) {
                keys[i] = rankKey(scores[i], i);
            }
            Arrays.sort(keys);
            int[] out = new int[size];
            for (int i = 0; i < size; i++) {
                out[i] = ids[(int) keys[i]];
            }
            return out;
        }
    }
}
