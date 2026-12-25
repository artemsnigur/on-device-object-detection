package com.louistrls.yolomini

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.net.Uri
import android.os.Binder
import android.os.ParcelFileDescriptor
import android.os.Process
import java.io.File

/** Shell-only, read-only export from the isolated non-debuggable benchmark APK. */
class BenchmarkResultsProvider : ContentProvider() {
    override fun onCreate() = true
    override fun getType(uri: Uri) = "application/json"
    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        check(Binder.getCallingUid() == 2000 || Binder.getCallingUid() == Process.myUid()) { "Only ADB shell may read benchmark results" }
        require(mode == "r")
        val parts = uri.pathSegments
        require(parts.size == 2 && parts[0].matches(Regex("[A-Za-z0-9_-]+")))
        require(parts[1] in setOf("state.json", "results.json", "mediapipe_graph.json"))
        val file = File(requireNotNull(context).filesDir, "phone_benchmark/${parts[0]}/${parts[1]}")
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    }
    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, selectionArgs: Array<out String>?, sortOrder: String?): Cursor? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri = throw UnsupportedOperationException()
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?) = 0
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = 0
}
