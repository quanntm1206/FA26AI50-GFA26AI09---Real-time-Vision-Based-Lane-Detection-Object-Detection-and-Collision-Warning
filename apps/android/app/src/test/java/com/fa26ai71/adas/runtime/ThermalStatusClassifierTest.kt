package com.fa26ai71.adas.runtime

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

class ThermalStatusClassifierTest {
    @Test
    fun `classifier maps Android thermal levels to runtime states`() {
        assertEquals(
            RuntimeThermalState.NORMAL,
            ThermalStatusClassifier.classify(PowerManager.THERMAL_STATUS_LIGHT),
        )
        assertEquals(
            RuntimeThermalState.LIMITED,
            ThermalStatusClassifier.classify(PowerManager.THERMAL_STATUS_MODERATE),
        )
        assertEquals(
            RuntimeThermalState.CRITICAL,
            ThermalStatusClassifier.classify(PowerManager.THERMAL_STATUS_CRITICAL),
        )
    }
}
