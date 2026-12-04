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
 * A query that is ready to be scored against the posting lists of a segment, see {@link QueryEncoder}. It is stateful: it
 * follows the posting list that is being visited, and is not thread safe.
 */
public interface PreparedQuery {

    /** The query as the posting list of the centroid with this ordinal sees it, as the visitor of a list does. */
    ListQuery forList(int centroidOrdinal) throws IOException;
}
