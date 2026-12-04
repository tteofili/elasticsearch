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
import org.elasticsearch.index.codec.vectors.OptimizedScalarQuantizer;
import org.elasticsearch.index.codec.vectors.diskbbq.QuantEncoding;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.CanonicalScorer;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.DocEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.ListQuery;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.OsqDocEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.OsqQueryEncoder;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.QueryTerms;
import org.elasticsearch.index.codec.vectors.diskbbq.quantize.VectorCorrections;
import org.elasticsearch.simdvec.ESVectorUtil;
import org.elasticsearch.test.ESTestCase;

import java.util.HexFormat;
import java.util.Locale;

/**
 * EXPERIMENT (not a regression test): runs the real OSQ and ASH encoders and query encoders on one tiny example (8 dimensions,
 * three vectors of one posting list and one query) and logs every intermediate number, to be quoted in the explainer.
 * Runs only with {@code -Dexp.example=true}.
 */
public class WorkedExampleExperimentTests extends ESTestCase {

    private static final float[] C = { 0.50f, -0.20f, 0.10f, 0.30f, -0.40f, 0.20f, 0.00f, 0.10f };
    private static final float[][] OFFSETS = {
        { 0.30f, -0.10f, 0.25f, -0.20f, 0.15f, 0.05f, -0.30f, 0.20f },
        { -0.25f, 0.20f, -0.05f, 0.30f, -0.10f, -0.20f, 0.10f, -0.15f },
        { 0.10f, 0.10f, -0.30f, -0.10f, 0.25f, 0.30f, 0.20f, -0.05f } };
    private static final float[] Q_OFFSET = { 0.20f, -0.15f, 0.30f, -0.10f, 0.10f, 0.10f, -0.25f, 0.15f };

    private static float[] plus(float[] a, float[] b) {
        float[] out = new float[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] + b[i];
        }
        return out;
    }

    private static String f(float v) {
        return String.format(Locale.ROOT, "%.4f", v);
    }

    private static String list(float[] v) {
        StringBuilder sb = new StringBuilder();
        for (float x : v) {
            sb.append(sb.length() == 0 ? "" : ",").append(f(x));
        }
        return sb.toString();
    }

    private static String ints(int[] v) {
        StringBuilder sb = new StringBuilder();
        for (int x : v) {
            sb.append(sb.length() == 0 ? "" : ",").append(x);
        }
        return sb.toString();
    }

    public void testExample() throws Exception {
        assumeTrue("exp.example is not set", Boolean.getBoolean("exp.example"));
        VectorSimilarityFunction sim = VectorSimilarityFunction.DOT_PRODUCT;
        int dim = C.length;
        float[][] docs = new float[OFFSETS.length][];
        for (int i = 0; i < docs.length; i++) {
            docs[i] = plus(C, OFFSETS[i]);
        }
        float[] q = plus(C, Q_OFFSET);
        logger.info("EX9 common centroid={} query={} queryResidual={}", list(C), list(q), list(Q_OFFSET));
        for (int i = 0; i < docs.length; i++) {
            logger.info(
                "EX9 doc{} vector={} residual={} exactDot={}",
                i + 1,
                list(docs[i]),
                list(OFFSETS[i]),
                f(ESVectorUtil.dotProduct(q, docs[i]))
            );
        }

        // ---- OSQ, 2-bit documents and 4-bit query
        QuantEncoding encoding = QuantEncoding.TWO_BIT_4BIT_QUERY;
        try (DocEncoder encoder = OsqDocEncoder.forField(sim, dim, encoding.bits(), docs.length)) {
            encoder.reset(C);
            for (float[] d : docs) {
                encoder.add(d.clone());
            }
            encoder.encode();
            ListQuery prepared = new OsqQueryEncoder(sim, encoding, dim, ordinal -> C).prepare(q.clone()).forList(0);
            QueryTerms terms = prepared.terms();
            OptimizedScalarQuantizer queryQuantizer = new OptimizedScalarQuantizer(sim, OptimizedScalarQuantizer.DEFAULT_LAMBDA, 1);
            int[] queryLevels = new int[dim];
            var qr = queryQuantizer.scalarQuantize(q.clone(), new float[dim], queryLevels, encoding.queryBits(), C);
            logger.info(
                "EX9 osq query levels={} lower={} upper={} sum={} additional={} step={}",
                ints(queryLevels),
                f(qr.lowerInterval()),
                f(qr.upperInterval()),
                qr.quantizedComponentSum(),
                f(qr.additionalCorrection()),
                f((qr.upperInterval() - qr.lowerInterval()) / ((1 << encoding.queryBits()) - 1))
            );
            logger.info(
                "EX9 osq terms exactPart={} decodedSum={} innerProductWeight={}",
                f(terms.exactPart()),
                f(terms.decodedSum()),
                f(terms.innerProductWeight())
            );
            int[] levels = new int[encoder.codeLength()];
            VectorCorrections decode = new VectorCorrections();
            int[] nativeLanes = new int[encoder.nativeLaneCount()];
            byte[] packed = new byte[encoder.packedLength()];
            for (int i = 0; i < docs.length; i++) {
                encoder.read(i, levels, decode);
                encoder.nativeLanes(i, nativeLanes);
                encoder.pack(i, packed, 0);
                float u = prepared.dotWithLevels(levels);
                logger.info(
                    "EX9 osq doc{} levels={} lower={} upper={} scale={} sum={} additional={} packed={} step={} lower={} exactPart={} dotWithLevels={} score={}",
                    i + 1,
                    ints(levels),
                    f(Float.intBitsToFloat(nativeLanes[0])),
                    f(Float.intBitsToFloat(nativeLanes[1])),
                    f(decode.step),
                    nativeLanes[3],
                    f(Float.intBitsToFloat(nativeLanes[2])),
                    HexFormat.of().formatHex(packed),
                    f(decode.step),
                    f(decode.lower),
                    f(decode.exactPart),
                    f(u),
                    f(CanonicalScorer.score(encoder, i, prepared))
                );
            }
        }

        // ---- ASH, 2-bit documents and 4-bit query, on its random orthogonal projection
        int bits = 2;
        int queryBits = 4;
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
        AshProjectionMatrix matrix = quantizer.train(ord -> new float[dim], 1, dim, ord -> new float[dim]).matrix();
        int nDims = matrix.nDims();
        float[] w = ESVectorUtil.transposeMatrix(matrix.wT(), nDims, dim);
        try (DocEncoder encoder = new AshDocEncoder(matrix, quantizer, w, sim, bits, docs.length)) {
            encoder.reset(C);
            for (float[] d : docs) {
                encoder.add(d.clone());
            }
            encoder.encode();
            ListQuery prepared = new AshQueryEncoder(matrix, queryBits, sim, ordinal -> C).prepare(q.clone()).forList(0);
            QueryTerms terms = prepared.terms();
            float[] qt = matrix.projectQuery(q);
            int[] queryLevels = new int[nDims];
            AshQueryEncoder.Grid grid = AshQueryEncoder.quantizeToLevels(qt, nDims, queryBits, queryLevels);
            logger.info("EX9 ash projectedQuery={} levels={} min={} step={}", list(qt), ints(queryLevels), f(grid.lower()), f(grid.step()));
            logger.info(
                "EX9 ash terms exactPart={} decodedSum={} innerProductWeight={}",
                f(terms.exactPart()),
                f(terms.decodedSum()),
                f(terms.innerProductWeight())
            );
            int[] levels = new int[encoder.codeLength()];
            VectorCorrections decode = new VectorCorrections();
            int[] nativeLanes = new int[encoder.nativeLaneCount()];
            byte[] packed = new byte[encoder.packedLength()];
            float[] latent = new float[nDims];
            for (int i = 0; i < docs.length; i++) {
                encoder.read(i, levels, decode);
                encoder.nativeLanes(i, nativeLanes);
                encoder.pack(i, packed, 0);
                encoder.latent(i, latent);
                float norm = (float) Math.sqrt(ESVectorUtil.dotProduct(latent, latent));
                for (int d = 0; d < nDims; d++) {
                    latent[d] /= norm;
                }
                float u = prepared.dotWithLevels(levels);
                logger.info(
                    "EX9 ash doc{} latentDirection={} levels={} scale={} offset={} sum={} packed={} step={} lower={} exactPart={} dotWithLevels={} score={}",
                    i + 1,
                    list(latent),
                    ints(levels),
                    f(Float.intBitsToFloat(nativeLanes[0])),
                    f(Float.intBitsToFloat(nativeLanes[1])),
                    nativeLanes[2],
                    HexFormat.of().formatHex(packed),
                    f(decode.step),
                    f(decode.lower),
                    f(decode.exactPart),
                    f(u),
                    f(CanonicalScorer.score(encoder, i, prepared))
                );
            }
        }
    }
}
