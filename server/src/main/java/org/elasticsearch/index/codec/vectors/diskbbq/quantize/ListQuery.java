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
 * A query as one posting list sees it, fixed once made: what the list needs of the query, see {@link CanonicalScorer}.
 * Immutable in what it answers, so that two lists can be held at once and the order of the calls does not matter.
 */
public interface ListQuery {

    /** What this list needs of the query. */
    QueryTerms terms() throws IOException;

    /**
     * The inner product of the decoded query and the levels of a vector: the one thing the scheme's kernel computes from the
     * packed bytes, see {@link CanonicalScorer}.
     */
    float dotWithLevels(int[] levels) throws IOException;

    /** Writes into {@code latent} the query as it should be scored against this list, exactly, in the space the scorer works in. */
    void exactLatent(float[] latent) throws IOException;

    /**
     * Writes into {@code latent} what the scorer ends up using in place of {@link #exactLatent}, the quantized query
     * brought back to the same scale and space. The distance between the two is the error that quantizing the query adds
     * to a score.
     */
    void servedLatent(float[] latent) throws IOException;
}
