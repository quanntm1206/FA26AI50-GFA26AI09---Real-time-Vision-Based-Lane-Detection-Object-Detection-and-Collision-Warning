package com.fa26ai71.adas.proto

import java.io.File

/**
 * lanes.csv writer of a run (app_fps_protocol_v1 amendment 6): the file of RunLogger.laneRow with the two trailing columns of
 * [LanesCsv.HEADER_VP] (vp_x, vp_y). One row per new lane result, written only when [seq] differs from the last written one (seq 0 = no
 * result yet), flushed per row. Created in the run folder [dir]; the run's [RunLogger] is opened with lanesCsv = false so the file
 * exists once.
 */
class LaneLog(dir: File) : AutoCloseable {
    private val out = File(dir, "lanes.csv").printWriter().also { it.println(LanesCsv.HEADER_VP) }
    private var lastSeq = 0L

    @Synchronized
    fun row(seq: Long, build: () -> String) {
        if (seq <= 0L || seq == lastSeq) return
        lastSeq = seq
        out.println(build())
        out.flush()
    }

    @Synchronized
    override fun close() {
        runCatching { out.close() }
    }
}
