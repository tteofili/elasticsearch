/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.diskbbq.calibrate;

import java.io.IOException;
import java.util.Random;

/**
 * How a quantizer reconstructs directions, as a sample of pairs: the component of the reconstruction along the quantized
 * direction, and the norm of the rest, per unit of gain. On uniformly random directions this is the codebook's constant of the
 * distortion-rate law (Algorithm 1 of the paper, generalized from the cosine to any gain: for a stored norm the component
 * along the direction is the cosine and the norm of the rest is the square root of one minus the squared cosine).
 *
 * @param alongDirection the sampled components of the reconstruction along the quantized direction
 * @param orthogonalNorm the sampled norms of the part of the reconstruction orthogonal to it
 * @param meanCosine mean cosine between a direction and its code
 */
public record CodebookProfile(float[] alongDirection, float[] orthogonalNorm, double meanCosine) {

    public static final int DEFAULT_SAMPLES = 3000;

    /** The codebook's constant, twice one minus the mean cosine: the expected squared angular error on a random direction. */
    public double angularError() {
        return 2 * (1 - meanCosine);
    }

    public int size() {
        return alongDirection.length;
    }

    /** Characterizes the codebook on uniformly random directions, with no corpus. */
    public static CodebookProfile sample(DistortionRateQuantizer quantizer, int samples, long seed) throws IOException {
        Random random = new Random(seed);
        return of(quantizer.reconstruct(new DistortionRateQuantizer.Residuals() {
            @Override
            public int size() {
                return samples;
            }

            @Override
            public float[] residual(int i) {
                return quantizer.sampleResidual(random);
            }
        }));
    }

    /** Characterizes the codebook on real residuals, which is what {@link IsotropyCheck} compares with random directions. */
    public static CodebookProfile measure(DistortionRateQuantizer quantizer, DistortionRateQuantizer.Residuals residuals)
        throws IOException {
        return of(quantizer.reconstruct(residuals));
    }

    static CodebookProfile of(DistortionRateQuantizer.Reconstruction[] reconstructions) {
        int n = 0;
        for (DistortionRateQuantizer.Reconstruction reconstruction : reconstructions) {
            if (reconstruction.isEmpty() == false) {
                n++;
            }
        }
        if (n == 0) {
            throw new IllegalArgumentException("no residual with a direction to characterize the codebook on");
        }
        float[] alongDirection = new float[n];
        float[] orthogonalNorm = new float[n];
        double cosineSum = 0;
        int kept = 0;
        for (DistortionRateQuantizer.Reconstruction reconstruction : reconstructions) {
            if (reconstruction.isEmpty()) {
                continue;
            }
            alongDirection[kept] = (float) reconstruction.alongDirection();
            orthogonalNorm[kept] = (float) reconstruction.orthogonalNorm();
            cosineSum += reconstruction.cosine();
            kept++;
        }
        return new CodebookProfile(alongDirection, orthogonalNorm, cosineSum / n);
    }
}
