/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.diskbbq.quantize;

import java.io.IOException;

/**
 * The score of a vector in a posting list, which every scheme computes as one formula:
 * <pre>
 *   score = query exact part + vector exact part
 *         + inner product weight * (vector step * dot with levels + vector lower * decoded sum)
 * </pre>
 * It follows from an identity that holds exactly. Measure the query and the vector from the centroid of the list, as the
 * query residual and the vector residual. The score of the dot product is the query's inner product with the centroid, plus
 * the vector's inner product with the centroid minus the centroid's squared norm, plus the inner product of the two
 * residuals. The squared distance is the squared norm of the query residual, plus that of the vector residual, minus twice
 * the inner product of the two residuals. Everything except that inner product is exact: the query's share is the
 * {@linkplain QueryTerms#exactPart() query exact part} and the vector's the {@linkplain VectorCorrections#exactPart vector exact
 * part}, and the weight of the inner product ({@link QueryTerms#innerProductWeight}) is 1 or -2.
 * <p>
 * Quantization replaces the inner product of the two residuals by the inner product of the decoded vector, {@code lower + step *
 * level}, and the decoded query. By bilinearity that is {@code step * dot with levels + lower * decoded sum}, where the dot with
 * levels is the inner product of the decoded query and the vector's levels ({@link ListQuery#dotWithLevels}), the only
 * thing a kernel computes from the codes, and the decoded sum is the sum of the decoded query ({@link QueryTerms#decodedSum}).
 * <p>
 * This is the scalar reference of what the scorers compute in bulk, and what they are tested against.
 */
public final class CanonicalScorer {

    private CanonicalScorer() {}

    public static float score(VectorCorrections vector, QueryTerms query, float dotWithLevels) {
        float decodedInnerProduct = vector.step * dotWithLevels + vector.lower * query.decodedSum();
        return query.exactPart() + vector.exactPart + query.innerProductWeight() * decodedInnerProduct;
    }

    /** The score of the {@code i}-th vector of the block that {@code encoder} holds, for the list that {@code query} is on. */
    public static float score(DocEncoder encoder, int i, ListQuery query) throws IOException {
        int[] levels = new int[encoder.codeLength()];
        VectorCorrections vector = new VectorCorrections();
        encoder.read(i, levels, vector);
        return score(vector, query.terms(), query.dotWithLevels(levels));
    }
}
