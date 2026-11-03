package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class VehicleTypeDecideTest {
    private val thr = VehicleTypeDecide.Thresholds()

    @Test
    fun decideTable() {
        val ok = VehicleTypeDecide.decide("car", 60.0, "low", 0.85, thr, "m")
        assertEquals("low", ok!!.label)
        assertEquals(0.85, ok.confidence, 1e-9)

        assertNull(VehicleTypeDecide.decide("car", 40.0, "low", 0.9, thr, "m"))
        assertNull(VehicleTypeDecide.decide("car", 60.0, "low", 0.5, thr, "m"))
        assertNull(VehicleTypeDecide.decide("bus", 80.0, "low", 0.9, thr, "m"))

        val heavy = VehicleTypeDecide.decide("truck", 80.0, "articulated_truck", 0.7, thr, "m")
        assertEquals("heavy_truck", heavy!!.label)

        val single = VehicleTypeDecide.decide("truck", 80.0, "single_unit_truck", 0.65, thr, "m")
        assertEquals("heavy_truck", single!!.label)

        assertNull(VehicleTypeDecide.decide("truck", 80.0, "work_van", 0.55, thr, "m"))
    }
}
