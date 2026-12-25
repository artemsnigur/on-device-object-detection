package com.louistrls.yolomini

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.net.Uri
import android.os.Binder
import android.os.ParcelFileDescriptor
import org.json.JSONObject
import java.io.File

/** Optional read-only verification by the ADB shell; ordinary sharing uses FileProvider. */
class ResearchAuditProvider: ContentProvider() {
    override fun onCreate() = true
    override fun getType(uri: Uri) = if(uri.lastPathSegment?.endsWith(".zip")==true) "application/zip" else "application/json"
    override fun openFile(uri: Uri,mode: String): ParcelFileDescriptor {
        check(Binder.getCallingUid()==2000 || Binder.getCallingUid()==android.os.Process.myUid())
        require(mode=="r" && uri.pathSegments.size==1)
        val app=requireNotNull(context)
        val latest=File(app.filesDir,"research/latest_state.json")
        val file=when(uri.lastPathSegment) {
            "state.json" -> latest
            "latest.zip" -> {
                val id=JSONObject(latest.readText()).getString("run_id");require(researchSafeName(id))
                File(app.cacheDir,"research_exports/YoloMiniResearch_$id.zip")
            }
            "voice_latest.zip" -> {
                val id=File(app.filesDir,"voice_research/latest.txt").readText().trim();require(researchSafeName(id))
                File(app.cacheDir,"research_exports/YoloMiniVoice_$id.zip")
            }
            else -> throw IllegalArgumentException("Unsupported audit file")
        }
        return ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_READ_ONLY)
    }
    override fun query(uri: Uri,p: Array<out String>?,s: String?,a: Array<out String>?,o: String?): Cursor? = null
    override fun insert(uri: Uri,v: ContentValues?): Uri = throw UnsupportedOperationException()
    override fun update(uri: Uri,v: ContentValues?,s: String?,a: Array<out String>?) = 0
    override fun delete(uri: Uri,s: String?,a: Array<out String>?) = 0
}
