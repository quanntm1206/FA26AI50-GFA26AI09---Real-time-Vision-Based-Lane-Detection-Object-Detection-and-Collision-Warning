package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint

/**
 * Up to [capacity] reusable ARGB_8888 bitmaps for frames handed to the async lane thread (replaces a fresh
 * Bitmap.copy per lane submit). A buffer of another size is dropped. Thread-safe.
 */
class BitmapPool(private val capacity: Int) {
    private val free = ArrayDeque<Bitmap>()
    private val paint = Paint() // no filtering: 1:1 draw is an exact pixel copy

    /** Exact copy of [src] into a pooled bitmap; hand it back with [release]. */
    fun copyOf(src: Bitmap): Bitmap {
        val dst = take(src.width, src.height)
        Canvas(dst).drawBitmap(src, 0f, 0f, paint)
        return dst
    }

    @Synchronized private fun take(w: Int, h: Int): Bitmap {
        while (free.isNotEmpty()) {
            val b = free.removeFirst()
            if (b.width == w && b.height == h && !b.isRecycled) return b
            b.recycle()
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    }

    @Synchronized fun release(b: Bitmap) {
        if (free.size < capacity && !b.isRecycled) free.addLast(b) else b.recycle()
    }
}
