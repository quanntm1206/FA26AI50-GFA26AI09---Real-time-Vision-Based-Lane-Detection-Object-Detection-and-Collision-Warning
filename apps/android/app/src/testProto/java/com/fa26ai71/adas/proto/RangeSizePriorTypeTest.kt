package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test
import kotlin.math.sqrt

class RangeSizePriorTypeTest {
    @Test
    fun estimateWithTypeMixtureMatchesHandComputed() {
        val json = """
            {"schema":"size-prior-v1","classes":{
              "car":{"height_m":1.6,"sigma_m":0.2,"length_m":4,"width_m":1.8}
            },"vehicle_types":{
              "low":{"height_m":1.4,"sigma_m":0.1,"length_m":4,"width_m":1.8}
            }}
        """.trimIndent()
        val prior = RangeSizePrior.fromJson(json)
        val fy = 1000.0
        val hPx = 50.0
        val w = 0.8
        val mu = w * 1.4 + (1 - w) * 1.6
        val second = w * (0.1 * 0.1 + 1.4 * 1.4) + (1 - w) * (0.2 * 0.2 + 1.6 * 1.6)
        val sigmaH = sqrt(second - mu * mu)
        val est = prior.estimateWithType(
            "car", hPx, fy, "low" to w, bumperOffsetM = 0.0,
            boxX1 = 10.0, boxY1 = 10.0, boxX2 = 60.0, boxY2 = 60.0,
            imageW = 200, imageH = 200,
        )
        assertNotNull(est)
        val expectedCam = fy * mu / hPx
        assertEquals(expectedCam, est!!.rangeM, 1e-9)
        val expectedSigma = expectedCam * sqrt(
            (sigmaH / mu) * (sigmaH / mu) + (2.0 / hPx) * (2.0 / hPx),
        )
        assertEquals(expectedSigma, est.sigmaM, 1e-9)

        // Edge-touching → class prior only.
        val edge = prior.estimateWithType(
            "car", hPx, fy, "low" to w, bumperOffsetM = 0.0,
            boxX1 = 0.0, boxY1 = 10.0, boxX2 = 50.0, boxY2 = 60.0,
            imageW = 200, imageH = 200,
        )
        val clsOnly = prior.estimate("car", hPx, fy, 0.0)!!
        assertEquals(clsOnly.rangeM, edge!!.rangeM, 1e-9)
    }
}
