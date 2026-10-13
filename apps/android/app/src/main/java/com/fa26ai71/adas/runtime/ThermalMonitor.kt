package com.fa26ai71.adas.runtime

import android.content.Context
import android.os.Build
import android.os.PowerManager

enum class RuntimeThermalState {
    NORMAL,
    LIMITED,
    CRITICAL,
}

object ThermalStatusClassifier {
    fun classify(status: Int): RuntimeThermalState = when {
        status >= PowerManager.THERMAL_STATUS_CRITICAL -> RuntimeThermalState.CRITICAL
        status >= PowerManager.THERMAL_STATUS_MODERATE -> RuntimeThermalState.LIMITED
        else -> RuntimeThermalState.NORMAL
    }
}

class ThermalMonitor(
    context: Context,
    private val onStateChanged: (RuntimeThermalState) -> Unit,
) {
    private val applicationContext = context.applicationContext
    private val powerManager = applicationContext.getSystemService(PowerManager::class.java)
    private val listener = PowerManager.OnThermalStatusChangedListener { status ->
        onStateChanged(ThermalStatusClassifier.classify(status))
    }
    private var started = false

    fun start() {
        if (started) return
        started = true
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            onStateChanged(ThermalStatusClassifier.classify(powerManager.currentThermalStatus))
            powerManager.addThermalStatusListener(applicationContext.mainExecutor, listener)
        } else {
            onStateChanged(RuntimeThermalState.NORMAL)
        }
    }

    fun stop() {
        if (!started) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            powerManager.removeThermalStatusListener(listener)
        }
        started = false
    }
}
