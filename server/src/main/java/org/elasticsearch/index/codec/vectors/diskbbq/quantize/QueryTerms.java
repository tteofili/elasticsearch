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
 * What a posting list needs of the query, the same for every scheme, see {@link CanonicalScorer}.
 *
 * @param exactPart the part of the score that is known exactly from the query and the centroid of the list
 * @param decodedSum the sum of the coordinates of the decoded query, which meets the lower value of each vector
 * @param innerProductWeight how the similarity weighs the inner product of the decoded query and vector: 1 for the dot product,
 *                           -2 for the Euclidean distance, which is a squared distance and so has the inner product twice and
 *                           subtracted
 */
public record QueryTerms(float exactPart, float decodedSum, float innerProductWeight) {}
