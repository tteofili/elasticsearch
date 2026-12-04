/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.diskbbq.quantize;

import org.apache.lucene.index.VectorSimilarityFunction;
import org.elasticsearch.index.codec.vectors.OptimizedScalarQuantizer;
import org.elasticsearch.index.codec.vectors.diskbbq.QuantEncoding;
import org.elasticsearch.simdvec.ESVectorUtil;
import org.elasticsearch.simdvec.ScoringQuery;

import java.io.IOException;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import static org.elasticsearch.index.codec.vectors.OptimizedScalarQuantizer.DEFAULT_LAMBDA;

/**
 * The query side of OSQ: the query is quantized against the centroid of each posting list that is visited, to the bits
 * of the query of its encoding, and the quantized queries of the last few lists are kept, as search comes back to them.
 */
public final class OsqQueryEncoder implements QueryEncoder {

    private static final int QUERY_CACHE_SIZE = 16;

    private final VectorSimilarityFunction similarity;
    private final QuantEncoding quantEncoding;
    private final int dimension;
    private final CentroidReader centroids;

    public OsqQueryEncoder(VectorSimilarityFunction similarity, QuantEncoding quantEncoding, int dimension, CentroidReader centroids) {
        this.similarity = similarity;
        this.quantEncoding = quantEncoding;
        this.dimension = dimension;
        this.centroids = centroids;
    }

    @Override
    public int latentDimension() {
        return dimension;
    }

    @Override
    public Prepared prepare(float[] query) {
        return new Prepared(query);
    }

    private record QueryQuantizerResult(OptimizedScalarQuantizer.QuantizationResult queryCorrections, ScoringQuery quantizedTarget) {}

    /**
     * A query for a search. A visitor follows the lists in two steps, {@link #reset} when it moves to a list and
     * {@link #quantizeQueryIfNecessary} when it first has to score one, so that a list that turns out to have nothing to
     * score does not cost a quantization.
     */
    public final class Prepared implements PreparedQuery {
        private final LinkedHashMap<Integer, QueryQuantizerResult> cache;
        private final float[] target;
        private final float[] scratch;
        private final int[] quantizationScratch;
        private final OptimizedScalarQuantizer quantizer;

        private int currentCentroidOrdinal = -2;
        private int nextCentroidOrdinal = -1;
        private byte[] evictedQuantizedQuery = null;
        private QueryQuantizerResult result = null;

        private Prepared(float[] target) {
            this.target = target;
            this.scratch = new float[dimension];
            this.quantizationScratch = new int[quantEncoding.discretizedDimensions(dimension)];
            this.quantizer = new OptimizedScalarQuantizer(similarity, DEFAULT_LAMBDA, 1);

            this.cache = new LinkedHashMap<>(QUERY_CACHE_SIZE, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<Integer, QueryQuantizerResult> eldest) {
                    if (size() > QUERY_CACHE_SIZE) {
                        evictedQuantizedQuery = eldest.getValue().quantizedTarget().bytes();
                        return true;
                    }
                    return false;
                }
            };
        }

        public void reset(int centroidOrdinal) {
            this.nextCentroidOrdinal = centroidOrdinal;
        }

        public void quantizeQueryIfNecessary() throws IOException {
            if (nextCentroidOrdinal != currentCentroidOrdinal) {
                var quantized = cache.get(nextCentroidOrdinal);
                if (quantized != null) {
                    result = quantized;
                    currentCentroidOrdinal = nextCentroidOrdinal;
                    return;
                }
                // reuse the evicted byte array to reduce allocations
                final byte[] quantizedQuery = Objects.requireNonNullElseGet(
                    evictedQuantizedQuery,
                    () -> new byte[quantEncoding.getQueryPackedLength(target.length)]
                );
                OptimizedScalarQuantizer.QuantizationResult queryCorrections = quantize(nextCentroidOrdinal);
                quantEncoding.packQuery(quantizationScratch, quantizedQuery);
                currentCentroidOrdinal = nextCentroidOrdinal;
                result = new QueryQuantizerResult(queryCorrections, new ScoringQuery(quantizedQuery));
                cache.put(nextCentroidOrdinal, result);
            }
        }

        /** Quantizes the query against the centroid with this ordinal, leaving the levels in the scratch. */
        private OptimizedScalarQuantizer.QuantizationResult quantize(int centroidOrdinal) throws IOException {
            return quantizer.scalarQuantize(
                target,
                scratch,
                quantizationScratch,
                quantEncoding.queryBits(),
                centroids.read(centroidOrdinal)
            );
        }

        public OptimizedScalarQuantizer.QuantizationResult getQueryCorrections() {
            return result.queryCorrections();
        }

        public ScoringQuery getQuantizedTarget() {
            return result.quantizedTarget();
        }

        @Override
        public ListQuery forList(int centroidOrdinal) throws IOException {
            float[] centroid = centroids.read(centroidOrdinal);
            OptimizedScalarQuantizer.QuantizationResult corrections = quantize(centroidOrdinal);
            float[] residual = new float[dimension];
            for (int d = 0; d < dimension; d++) {
                residual[d] = target[d] - centroid[d];
            }
            return new OsqListQuery(
                corrections,
                Arrays.copyOf(quantizationScratch, dimension),
                residual,
                ESVectorUtil.dotProduct(centroid, centroid)
            );
        }
    }

    /** The query quantized against the centroid of one list: its levels, and the lower and upper end of its grid. */
    private final class OsqListQuery implements ListQuery {
        private final OptimizedScalarQuantizer.QuantizationResult corrections;
        private final int[] levels;
        private final float[] residual;
        private final float centroidSquaredNorm;
        private final float step;

        private OsqListQuery(
            OptimizedScalarQuantizer.QuantizationResult corrections,
            int[] levels,
            float[] residual,
            float centroidSquaredNorm
        ) {
            this.corrections = corrections;
            this.levels = levels;
            this.residual = residual;
            this.centroidSquaredNorm = centroidSquaredNorm;
            this.step = (corrections.upperInterval() - corrections.lowerInterval()) * (1f / ((1 << quantEncoding.queryBits()) - 1));
        }

        @Override
        public QueryTerms terms() {
            // the decoded query is lower + step * level, so its sum is lower * dimension + step * the sum of its levels
            float decodedSum = corrections.lowerInterval() * dimension + step * corrections.quantizedComponentSum();
            boolean euclidean = similarity == VectorSimilarityFunction.EUCLIDEAN;
            // what is exact of the query and the centroid; the dot product also has the centroid's squared norm, once, which is
            // the vector's share in its exact term for the other similarity
            float exactPart = euclidean ? corrections.additionalCorrection() : corrections.additionalCorrection() - centroidSquaredNorm;
            return new QueryTerms(exactPart, decodedSum, euclidean ? -2f : 1f);
        }

        @Override
        public float dotWithLevels(int[] vectorLevels) {
            // <lower + step * query levels, vector levels> = step * <query levels, vector levels> + lower * their sum
            long dot = 0;
            long levelSum = 0;
            for (int d = 0; d < dimension; d++) {
                dot += (long) vectorLevels[d] * levels[d];
                levelSum += vectorLevels[d];
            }
            return step * dot + corrections.lowerInterval() * levelSum;
        }

        @Override
        public void exactLatent(float[] latent) {
            System.arraycopy(residual, 0, latent, 0, dimension);
        }

        @Override
        public void servedLatent(float[] latent) {
            for (int d = 0; d < dimension; d++) {
                latent[d] = corrections.lowerInterval() + step * levels[d];
            }
        }
    }
}
