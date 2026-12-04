/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.ash;

import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.util.VectorUtil;
import org.elasticsearch.index.codec.vectors.OptimizedScalarQuantizer;
import org.elasticsearch.index.codec.vectors.diskbbq.QuantEncoding;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.CanonicalScorer;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.DocEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.ListQuery;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.OsqDocEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.OsqQueryEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.VectorCorrections;
import org.elasticsearch.simdvec.ESVectorUtil;
import org.elasticsearch.test.ESTestCase;

import java.io.IOException;

import static org.apache.lucene.index.VectorSimilarityFunction.DOT_PRODUCT;
import static org.apache.lucene.index.VectorSimilarityFunction.EUCLIDEAN;
import static org.elasticsearch.index.codec.vectors.OptimizedScalarQuantizer.DEFAULT_LAMBDA;

/**
 * The scoring formula has one structure underneath, for OSQ and for ASH:
 * <pre>
 *   score = query exact part + vector exact part
 *         + inner product weight * (vector step * dot with levels + vector lower * decoded sum)
 * </pre>
 * The exact parts depend on the similarity, the inner product weight is +1 for the dot product and -2 for the Euclidean
 * distance, a vector is rebuilt as {@code lower + step * level} and the query as {@code queryLower + queryStep * level}, the dot
 * with levels is the inner product of the decoded query and the vector's levels (the only term a kernel computes from the codes,
 * for these decoders {@code queryStep * dot of levels + queryLower * level sum}), and the decoded sum is the sum of the decoded
 * query. Nothing else is free: this test builds the score from those pieces alone and checks it against what
 * {@link CanonicalScorer} gives for codes made by the generic encoders.
 */
public class UnifiedScoreFormTests extends ESTestCase {

    private static final int DIMENSION = 128;
    private static final int VECTOR_COUNT = 48;

    private static float innerProductWeight(VectorSimilarityFunction similarity) {
        return similarity == EUCLIDEAN ? -2f : 1f;
    }

    /**
     * The exact parts of a score, from the query, the vector and the centroid. For the dot product: the query's inner product
     * with the centroid, plus the vector's, minus the centroid's squared norm. For the Euclidean distance: the squared distance
     * of the query to the centroid plus that of the vector.
     */
    private static float exactParts(VectorSimilarityFunction similarity, float[] query, float[] vector, float[] centroid) {
        if (similarity == EUCLIDEAN) {
            return ESVectorUtil.squareDistance(query, centroid) + ESVectorUtil.squareDistance(vector, centroid);
        }
        return ESVectorUtil.dotProduct(query, centroid) + ESVectorUtil.dotProduct(vector, centroid) - ESVectorUtil.dotProduct(
            centroid,
            centroid
        );
    }

    public void testOsqIsTheUnifiedForm() throws IOException {
        for (QuantEncoding encoding : new QuantEncoding[] {
            QuantEncoding.ONE_BIT_4BIT_QUERY,
            QuantEncoding.TWO_BIT_4BIT_QUERY,
            QuantEncoding.FOUR_BIT_SYMMETRIC }) {
            for (VectorSimilarityFunction similarity : new VectorSimilarityFunction[] { DOT_PRODUCT, EUCLIDEAN }) {
                checkOsq(encoding, similarity);
            }
        }
    }

    private void checkOsq(QuantEncoding encoding, VectorSimilarityFunction similarity) throws IOException {
        float[] common = AshUtils.randomGaussians(random(), DIMENSION);
        float[] query = AshUtils.randomGaussians(random(), DIMENSION);
        float[][] vectors = new float[VECTOR_COUNT][];
        for (int i = 0; i < VECTOR_COUNT; i++) {
            vectors[i] = AshUtils.randomGaussians(random(), DIMENSION);
        }
        for (int d = 0; d < DIMENSION; d++) {
            query[d] += common[d];
            for (float[] vector : vectors) {
                vector[d] += common[d];
            }
        }
        if (similarity == DOT_PRODUCT) {
            VectorUtil.l2normalize(query);
            for (float[] vector : vectors) {
                VectorUtil.l2normalize(vector);
            }
        }
        float[] centroid = new float[DIMENSION];
        for (float[] vector : vectors) {
            for (int d = 0; d < DIMENSION; d++) {
                centroid[d] += vector[d] / VECTOR_COUNT;
            }
        }
        String label = "osq " + encoding + " " + similarity;

        // the query as a decoder, queryLower + queryStep * level, against the centroid of the list
        int[] queryLevels = new int[DIMENSION];
        var queryCorrections = new OptimizedScalarQuantizer(similarity, DEFAULT_LAMBDA, 1).scalarQuantize(
            query.clone(),
            new float[DIMENSION],
            queryLevels,
            encoding.queryBits(),
            centroid
        );
        float queryLower = queryCorrections.lowerInterval();
        float queryStep = (queryCorrections.upperInterval() - queryCorrections.lowerInterval()) / ((1 << encoding.queryBits()) - 1);
        float decodedSum = queryLower * DIMENSION + queryStep * queryCorrections.quantizedComponentSum();

        try (DocEncoder encoder = OsqDocEncoder.forField(similarity, DIMENSION, encoding.bits(), VECTOR_COUNT)) {
            encoder.reset(centroid);
            for (float[] vector : vectors) {
                encoder.add(vector.clone());
            }
            encoder.encode();
            ListQuery prepared = new OsqQueryEncoder(similarity, encoding, DIMENSION, ordinal -> centroid).prepare(query.clone())
                .forList(0);
            int[] levels = new int[encoder.codeLength()];
            VectorCorrections decoded = new VectorCorrections();
            for (int i = 0; i < VECTOR_COUNT; i++) {
                encoder.read(i, levels, decoded);
                // the kernel's one output: the inner product of the decoded query with the vector's levels
                float levelsDot = 0;
                for (int d = 0; d < DIMENSION; d++) {
                    levelsDot += (float) levels[d] * queryLevels[d];
                }
                float dotWithLevels = queryStep * levelsDot + queryLower * decoded.levelSum;
                float unified = exactParts(similarity, query, vectors[i], centroid) + innerProductWeight(similarity) * (decoded.step
                    * dotWithLevels + decoded.lower * decodedSum);
                float canonical = CanonicalScorer.score(encoder, i, prepared);
                assertEquals(label + " vector " + i, canonical, unified, 1e-3f * Math.max(1f, Math.abs(canonical)));
            }
        }
    }

    public void testAshIsTheUnifiedForm() throws IOException {
        for (int bits : new int[] { 2, 4 }) {
            for (VectorSimilarityFunction similarity : new VectorSimilarityFunction[] { DOT_PRODUCT, EUCLIDEAN }) {
                for (int queryBits : new int[] { 0, 4 }) {
                    checkAsh(bits, similarity, queryBits);
                }
            }
        }
    }

    private void checkAsh(int bits, VectorSimilarityFunction similarity, int queryBits) throws IOException {
        String label = "ash bits=" + bits + " " + similarity + " queryBits=" + queryBits;
        AsymmetricHashingQuantizer quantizer = new AsymmetricHashingQuantizer(
            1.0f,
            Integer.MAX_VALUE,
            bits,
            AsymmetricHashingQuantizer.Method.RANDOM,
            0,
            1,
            42L,
            null
        );
        AshProjectionMatrix matrix = quantizer.train(ord -> new float[DIMENSION], 1, DIMENSION, i -> new float[DIMENSION]).matrix();
        int latentDimension = matrix.nDims();
        float[] centroid = AshUtils.randomGaussians(random(), DIMENSION);
        float[] query = AshUtils.randomGaussians(random(), DIMENSION);
        float[][] vectors = new float[VECTOR_COUNT][];
        for (int i = 0; i < VECTOR_COUNT; i++) {
            vectors[i] = AshUtils.randomGaussians(random(), DIMENSION);
            for (int d = 0; d < DIMENSION; d++) {
                vectors[i][d] += centroid[d];
            }
        }
        float centerLevel = ((1 << bits) - 1) / 2.0f;
        // ASH does not center the query per list: it decodes the projected raw query, and takes the centroid out on the vector side
        float[] projectedQuery = matrix.projectQuery(query);
        int[] queryLevels = new int[latentDimension];
        AshQueryEncoder.Grid grid = queryBits > 0
            ? AshQueryEncoder.quantizeToLevels(projectedQuery, latentDimension, queryBits, queryLevels)
            : null;
        float queryLower = grid == null ? 0f : grid.lower();
        float queryStep = grid == null ? 1f : grid.step();
        float decodedSum;
        if (grid == null) {
            decodedSum = 0;
            for (float coordinate : projectedQuery) {
                decodedSum += coordinate;
            }
        } else {
            int queryLevelSum = 0;
            for (int level : queryLevels) {
                queryLevelSum += level;
            }
            decodedSum = queryLower * latentDimension + queryStep * queryLevelSum;
        }
        float[] projectedCentroid = ESVectorUtil.matrixVectorMultiply(matrix.wT(), latentDimension, DIMENSION, centroid);
        float[] latentToOriginal = ESVectorUtil.transposeMatrix(matrix.wT(), latentDimension, DIMENSION);

        try (DocEncoder encoder = new AshDocEncoder(matrix, quantizer, latentToOriginal, similarity, bits, VECTOR_COUNT)) {
            encoder.reset(centroid);
            for (float[] vector : vectors) {
                encoder.add(vector.clone());
            }
            encoder.encode();
            ListQuery prepared = new AshQueryEncoder(matrix, queryBits, similarity, ordinal -> centroid).prepare(query.clone()).forList(0);
            int[] levels = new int[encoder.codeLength()];
            VectorCorrections decoded = new VectorCorrections();
            float[] centeredCode = new float[latentDimension];
            for (int i = 0; i < VECTOR_COUNT; i++) {
                encoder.read(i, levels, decoded);
                // the vector is rebuilt as step * (level - centerLevel), that is lower + step * level with lower = -step * centerLevel
                float vectorLower = -decoded.step * centerLevel;
                float dotWithLevels;
                if (grid == null) {
                    dotWithLevels = 0;
                    for (int d = 0; d < latentDimension; d++) {
                        dotWithLevels += projectedQuery[d] * levels[d];
                    }
                } else {
                    float levelsDot = 0;
                    for (int d = 0; d < latentDimension; d++) {
                        levelsDot += (float) levels[d] * queryLevels[d];
                    }
                    dotWithLevels = queryStep * levelsDot + queryLower * decoded.levelSum;
                }
                // the centroid's share of the uncentered query, which the scorer would estimate from the codes, is replaced by its
                // exact value: the vector's exact part is corrected for it
                for (int d = 0; d < latentDimension; d++) {
                    centeredCode[d] = levels[d] - centerLevel;
                }
                float centeringCorrection = -decoded.step * ESVectorUtil.dotProduct(projectedCentroid, centeredCode);
                float weight = innerProductWeight(similarity);
                float unified = exactParts(similarity, query, vectors[i], centroid) + weight * (decoded.step * dotWithLevels + vectorLower
                    * decodedSum + centeringCorrection);
                float canonical = CanonicalScorer.score(encoder, i, prepared);
                assertEquals(label + " vector " + i, canonical, unified, 1e-3f * Math.max(1f, Math.abs(canonical)));
            }
        }
    }
}
