package com.fa26ai71.adas.proto

/** addendum_80p: in a video replay a hand move of the SIM slider ignores the loaded GPS CSV (speed and road timeline) until the next video. */
object ReplaySpeed {
    fun gps(csv: GpsCsvSpeed?, simOverride: Boolean): GpsCsvSpeed? = if (simOverride) null else csv
    fun overrides(fromUser: Boolean, videoReplay: Boolean): Boolean = fromUser && videoReplay
}
