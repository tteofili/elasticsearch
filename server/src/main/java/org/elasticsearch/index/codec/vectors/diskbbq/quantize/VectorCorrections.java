/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.diskbbq.quantize;

/**
 * What a scheme keeps of each vector besides its code, in the same terms for every scheme, see {@link CanonicalScorer}: the
 * vector is rebuilt from its levels as {@code lower + step * level} in every coordinate, and {@code exactPart} is the part of
 * its score that is known exactly, which depends on the vector, its centroid and the similarity but not on the query. The sum
 * of the levels is what a scorer needs to correct for the lower value.
 * <p>
 * A mutable holder, to be filled by {@link DocEncoder#read} without allocating for each vector.
 */
public final class VectorCorrections {
    /** How much one level step is worth in the rebuilt vector. */
    public float step;
    /** What level 0 stands for in the rebuilt vector. */
    public float lower;
    /** The sum of the levels, which a scorer needs to correct for the lower value of the levels. */
    public int levelSum;
    /** The exact part of the vector's score, added to it as it is. */
    public float exactPart;
}
