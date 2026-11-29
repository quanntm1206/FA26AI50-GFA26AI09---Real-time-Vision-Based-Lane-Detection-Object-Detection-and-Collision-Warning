package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RangeSizePriorTest {
    @Test
    fun rangeFromHeightAndAliases() {
        val json = (
            "{\"schema\":\"size-prior-v1\",\"classes\":{" +
                "\"car\":{\"height_m\":1.5,\"sigma_m\":0.2,\"length_m\":4,\"width_m\":1.8}," +
                "\"person\":{\"height_m\":1.7,\"sigma_m\":0.15,\"length_m\":0.7,\"width_m\":0.6}" +
                "}}"
            )
        val prior = RangeSizePrior.fromJson(json)
        val fy = RangeSizePrior.fyForFrameWidth(1280)
        assertEquals(2663.16 * (1280 / 4000.0), fy, 1e-6)
        val est = prior.estimate("car", boxHeightPx = 50.0, fy = fy, bumperOffsetM = 1.6)
        assertNotNull(est)
        val expectedCam = fy * 1.5 / 50.0
        assertEquals(expectedCam - 1.6, est!!.rangeM, 1e-6)
        assertTrue(est.sigmaM > 0)
        assertNotNull(prior.estimate("pedestrian", 40.0, fy, 1.6))
    }
}
