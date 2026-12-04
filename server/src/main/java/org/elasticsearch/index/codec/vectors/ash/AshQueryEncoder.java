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
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.CentroidReader;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.ListQuery;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.PreparedQuery;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.QueryEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.QueryTerms;
import org.elasticsearch.simdvec.ESVectorUtil;

import java.io.IOException;

/**
 * The query side of ASH: the query is projected into the latent space once, with the int8 product of
 * {@link AshProjectionMatrix#projectQuery}, and, for the integer scorer, quantized once to {@code queryBitsPerDim} bits
 * with a min-max grid. Unlike OSQ nothing is done to it per posting list: what changes from one list to the next is the
 * exact inner product with its centroid, which the visitor computes.
 */
public final class AshQueryEncoder implements QueryEncoder {

    private final AshProjectionMatrix matrix;
    private final int queryBitsPerDim;
    private final VectorSimilarityFunction similarity;
    private final CentroidReader centroids;

    /**
     * @param queryBitsPerDim bits per latent dimension of the query, or 0 when the scorer takes the projected query as it is
     * @param centroids reads the centroid of a posting list, for what the query needs of it
     */
    public AshQueryEncoder(AshProjectionMatrix matrix, int queryBitsPerDim, VectorSimilarityFunction similarity, CentroidReader centroids) {
        this.matrix = matrix;
        this.queryBitsPerDim = queryBitsPerDim;
        this.similarity = similarity;
        this.centroids = centroids;
    }

    @Override
    public int latentDimension() {
        return matrix.nDims();
    }

    @Override
    public PreparedQuery prepare(float[] query) {
        return new Prepared(query);
    }

    /**
     * The min-max grid that a projected query is quantized to: level {@code n} stands for {@code lower + n * step}.
     *
     * @param levelsPerUnit the factor from a value to a level, {@code 1} when the query is constant
     */
    record Grid(float lower, float levelsPerUnit, float step) {}

    /**
     * Quantizes a projected query to {@code bits} bits on its min-max grid.
     *
     * @param levels receives the level of each of the {@code nDims} coordinates
     */
    static Grid quantizeToLevels(float[] projected, int nDims, int bits, int[] levels) {
        int numQueryLevels = 1 << bits;

        float lowest = Float.MAX_VALUE, highest = -Float.MAX_VALUE;
        for (int j = 0; j < nDims; j++) {
            lowest = Math.min(lowest, projected[j]);
            highest = Math.max(highest, projected[j]);
        }
        float range = highest - lowest;
        float levelsPerUnit = range > 0 ? (numQueryLevels - 1) / range : 1.0f;
        float step = range > 0 ? range / (numQueryLevels - 1) : 0f;

        for (int j = 0; j < nDims; j++) {
            levels[j] = Math.clamp(Math.round((projected[j] - lowest) * levelsPerUnit), 0, numQueryLevels - 1);
        }
        return new Grid(lowest, levelsPerUnit, step);
    }

    private final class Prepared implements PreparedQuery {
        private final float[] query;
        // what the scorer starts from, once for the search: the int8 projection of the query, quantized on its grid
        private final float[] projected;
        private final int[] levels;
        private final Grid grid;

        private Prepared(float[] query) {
            this.query = query;
            this.projected = matrix.projectQuery(query);
            this.levels = new int[matrix.nDims()];
            this.grid = queryBitsPerDim > 0 ? quantizeToLevels(projected, projected.length, queryBitsPerDim, levels) : null;
        }

        @Override
        public ListQuery forList(int centroidOrdinal) {
            // the query is the same for every list: only what the scorer adds for the centroid of the list changes
            return new AshListQuery(centroidOrdinal, this);
        }
    }

    /** The query as one list sees it: the projected query is shared by every list, the centroid's share of it is the list's own. */
    private final class AshListQuery implements ListQuery {
        private final int centroidOrdinal;
        private final Prepared prepared;
        private final float[] levelsAsFloats;

        private AshListQuery(int centroidOrdinal, Prepared prepared) {
            this.centroidOrdinal = centroidOrdinal;
            this.prepared = prepared;
            this.levelsAsFloats = new float[matrix.nDims()];
        }

        @Override
        public void exactLatent(float[] latent) {
            ESVectorUtil.matrixVectorMultiply(matrix.wT(), matrix.nDims(), matrix.originalDim(), prepared.query, latent);
        }

        @Override
        public void servedLatent(float[] latent) {
            for (int j = 0; j < prepared.projected.length; j++) {
                latent[j] = prepared.grid == null
                    ? prepared.projected[j]
                    : prepared.grid.lower() + prepared.levels[j] * prepared.grid.step();
            }
        }

        @Override
        public QueryTerms terms() throws IOException {
            float[] query = prepared.query;
            float[] centroid = centroids.read(centroidOrdinal);
            float queryDotCentroid = ESVectorUtil.dotProduct(query, centroid, query.length);
            // the decoded query is the projected query itself, or its quantization lower + step * level
            float decodedSum;
            if (prepared.grid == null) {
                decodedSum = 0;
                for (float coordinate : prepared.projected) {
                    decodedSum += coordinate;
                }
            } else {
                int levelSum = 0;
                for (int level : prepared.levels) {
                    levelSum += level;
                }
                decodedSum = prepared.grid.lower() * matrix.nDims() + prepared.grid.step() * levelSum;
            }
            if (similarity != VectorSimilarityFunction.EUCLIDEAN) {
                return new QueryTerms(queryDotCentroid, decodedSum, 1f);
            }
            // the squared distance is the squared norm of the query residual plus that of the vector residual minus twice their
            // inner product: the exact terms, with the centroid's squared norm that the vector's exact part does not carry, and the
            // weight of the inner product
            return new QueryTerms(
                ESVectorUtil.squareDistance(query, centroid) - 2 * ESVectorUtil.dotProduct(centroid, centroid),
                decodedSum,
                -2f
            );
        }

        @Override
        public float dotWithLevels(int[] vectorLevels) {
            int nDims = matrix.nDims();
            if (prepared.grid != null) {
                // <lower + step * query levels, vector levels> = step * <query levels, vector levels> + lower * their sum
                long dot = 0;
                long levelSum = 0;
                for (int j = 0; j < nDims; j++) {
                    dot += (long) prepared.levels[j] * vectorLevels[j];
                    levelSum += vectorLevels[j];
                }
                return prepared.grid.step() * dot + prepared.grid.lower() * levelSum;
            }
            for (int j = 0; j < nDims; j++) {
                levelsAsFloats[j] = vectorLevels[j];
            }
            return ESVectorUtil.dotProduct(prepared.projected, levelsAsFloats, nDims);
        }
    }
}
