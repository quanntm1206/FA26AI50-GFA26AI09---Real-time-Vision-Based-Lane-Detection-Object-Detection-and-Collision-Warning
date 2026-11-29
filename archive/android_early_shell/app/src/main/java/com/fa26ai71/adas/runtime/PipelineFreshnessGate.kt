package com.fa26ai71.adas.runtime

class PipelineFreshnessGate(
    private val staleAfterNs: Long,
) {
    private var lastValidOutputNs: Long? = null
    private var lastObservedOutputNs: Long? = null

    init {
        require(staleAfterNs > 0L)
    }

    @Synchronized
    fun record(receivedAtElapsedRealtimeNs: Long, valid: Boolean) {
        require(receivedAtElapsedRealtimeNs >= 0L)
        val lastObserved = lastObservedOutputNs
        if (lastObserved != null && receivedAtElapsedRealtimeNs < lastObserved) return
        lastObservedOutputNs = receivedAtElapsedRealtimeNs
        lastValidOutputNs = if (valid) receivedAtElapsedRealtimeNs else null
    }

    @Synchronized
    fun isReady(nowNs: Long): Boolean {
        val last = lastValidOutputNs ?: return false
        return nowNs >= last && nowNs - last <= staleAfterNs
    }
}
