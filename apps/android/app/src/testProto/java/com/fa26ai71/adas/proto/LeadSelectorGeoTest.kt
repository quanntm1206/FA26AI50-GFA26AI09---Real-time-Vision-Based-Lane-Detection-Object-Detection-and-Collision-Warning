package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Geometric ego corridor |X| <= 1.75 m from the camera intrinsics, used when there is no ego lane (lead=geo). */
class LeadSelectorGeoTest {
    // KITTI 0000 intrinsics: cx 609.5593, cy 172.854, camera height 1.65 m, image 1242 x 375
    private val geo = GeoCorridor(cx = 609.5593f, horizonY = 172.854f, camH = 1.65f, halfWidthM = 1.75f)

    private fun car(id: Int, bottomCx: Float, bottomY: Float, range: Double) =
        Track(id, DetBox(bottomCx - 40f, bottomY - 60f, bottomCx + 40f, bottomY, 0.9f, 2, "car"), 0, 3, rangeM = range)

    @Test
    fun lateralOfBoxBottomCentre() {
        // X = (u - cx) * camH / (y - horizon) = 200 * 1.65 / 202.146
        assertEquals(1.6325, geo.lateralM(car(1, 809.5593f, 375f, 10.0))!!.toDouble(), 1e-3)
        assertNull(geo.lateralM(car(1, 809.5593f, 170f, 10.0)))   // above the horizon: no ground point
    }

    @Test
    fun geoCorridorKeepsACarThatTheFrameFractionCorridorDrops() {
        val t = car(1, 809.5593f, 375f, 10.0)   // X = 1.63 m: in the 3.5 m lane, 200 px from the centre
        assertNull(LeadSelector.select(listOf(t), null, 1242, 375, yHorizonFrac = 172.854f / 375f))
        assertEquals(1, LeadSelector.select(listOf(t), null, 1242, 375, yHorizonFrac = 172.854f / 375f, geo = geo)?.id)
    }

    @Test
    fun geoCorridorDropsAnAdjacentLaneCar() {
        val adj = car(2, 609.5593f + 260f, 375f, 8.0)   // X = 2.12 m
        val ego = car(3, 609.5593f + 20f, 300f, 20.0)
        assertEquals(3, LeadSelector.select(listOf(adj, ego), null, 1242, 375, geo = geo)?.id)
    }
}
