package com.fa26ai71.adas.teach

import android.content.Context
import android.os.Build
import android.os.StatFs
import android.os.storage.StorageManager
import android.provider.MediaStore

/**
 * Where a recording session is written: the phone's primary shared storage or a removable SD card, addressed by
 * MediaStore volume name (no extra permission needed for files the app creates itself).
 */
data class StorageTarget(val volume: String, val removable: Boolean) {
    val label: String get() = if (removable) "THẺ NHỚ" else "MÁY"

    companion object {
        val PRIMARY = StorageTarget(MediaStore.VOLUME_EXTERNAL_PRIMARY, removable = false)

        /** Primary first, then any mounted removable volumes (SD cards). */
        fun available(context: Context): List<StorageTarget> {
            val names = MediaStore.getExternalVolumeNames(context)
            val others = names.filter { it != MediaStore.VOLUME_EXTERNAL_PRIMARY }.sorted().map { StorageTarget(it, removable = true) }
            return listOf(PRIMARY) + others
        }

        /** Free bytes on the volume, or null when the platform does not expose its mount point. */
        fun freeBytes(context: Context, target: StorageTarget): Long? = runCatching {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
            val sm = context.getSystemService(StorageManager::class.java)
            val vol = sm.storageVolumes.firstOrNull { it.mediaStoreVolumeName == target.volume } ?: return null
            val dir = vol.directory ?: return null
            StatFs(dir.path).availableBytes
        }.getOrNull()
    }
}
