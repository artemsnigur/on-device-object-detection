package com.louistrls.yolomini

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ApplicationInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.hardware.display.DisplayManager
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.TensorFlowLite
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.Executors
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.abs

/** Runs on-device without a host, network connection, account or camera permission. */
internal object ResearchBenchmarkRunner {
    private val worker = Executors.newSingleThreadExecutor { r -> Thread(r,"research-benchmark") }
    private val main = Handler(Looper.getMainLooper())
    @Volatile var running = false; private set
    @Volatile var foreground = false
    @Volatile private var stopRequested = false
    @Volatile private var current = "{}"
    private var listener: ((JSONObject) -> Unit)? = null
    private lateinit var app: Context
    private lateinit var session: File
    private lateinit var protocol: JSONObject
    private val unavailable = mutableMapOf<String,String>()
    private var blocksDone = 0
    private var runId = ""

    fun observe(context: Context, callback: ((JSONObject) -> Unit)?) {
        app=context.applicationContext
        listener=callback
        if(!running) {
            val old=File(app.filesDir,"research/latest_state.json")
            if(old.exists()) {
                val saved=JSONObject(old.readText())
                if(saved.optBoolean("running")) {
                    saved.put("running",false).put("status","interrupted")
                        .put("message","The app process ended. Saved blocks are available to share. Start a new run when ready.")
                    val id=saved.optString("run_id")
                    if(researchSafeName(id)) {
                        val folder=File(app.filesDir,"research/sessions/$id")
                        if(folder.isDirectory) {
                            write(File(folder,"state.json"),saved)
                            write(File(folder,"recovery.json"),JSONObject().put("reason","App process ended before completion"))
                        }
                    }
                    write(old,saved);current=saved.toString()
                } else current=saved.toString()
            }
        }
        callback?.invoke(JSONObject(current))
    }

    fun start(context: Context, displayMode: String) {
        if(running) return
        require(displayMode in listOf("phone_only","bt40_connected"))
        app=context.applicationContext;running=true;stopRequested=false;blocksDone=0;unavailable.clear()
        runId=SimpleDateFormat("yyyyMMdd'T'HHmmss'Z'",Locale.US).apply { timeZone=TimeZone.getTimeZone("UTC") }.format(Date())+"_"+UUID.randomUUID().toString().take(8)
        session=File(app.filesDir,"research/sessions/$runId").apply { check(mkdirs()) }
        update("checking","Checking the bundled models and photos")
        worker.execute {
            val bitmaps=mutableListOf<Bitmap>()
            try {
                check(app.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) { "Use the non-debuggable research APK" }
                check(!Debug.isDebuggerConnected())
                protocol=JSONObject(String(asset("research/protocol.json"),Charsets.UTF_8))
                write(File(session,"protocol.json"),protocol)
                write(File(session,"device.json"),device(displayMode))
                val images=protocol.getJSONArray("images");check(images.length()==78)
                val models=protocol.getJSONArray("models");check(models.length()==6)
                for(i in 0 until images.length()) {
                    val image=images.getJSONObject(i)
                    check(hashAsset(image.getString("asset"))==image.getString("sha256")) { "Bundled image hash mismatch" }
                }
                for(i in 0 until models.length()) {
                    val spec=models.getJSONObject(i);val key=spec.getString("key")
                    try {
                        check(hashAsset(spec.getString("asset"))==spec.getString("sha256")) { "Model hash mismatch" }
                        preflight(spec,images)
                    } catch(e: Exception) { if(e is ResearchStopped) throw e;failModel(key,e) }
                      catch(e: LinkageError) { failModel(key,e) }
                    checkStop()
                }
                // Quality is measured on this device; no desktop AP is copied into its results.
                for(i in 0 until models.length()) {
                    val spec=models.getJSONObject(i);val key=spec.getString("key")
                    if(key in unavailable) continue
                    update("quality","Checking photo predictions: ${spec.getString("label")}",key)
                    try { quality(spec,images) }
                    catch(e: Exception) { if(e is ResearchStopped) throw e;failModel(key,e) }
                    catch(e: LinkageError) { failModel(key,e) }
                }
                check(unavailable.size<6) { "No model completed the device checks" }
                update("preparing","Loading the 78 benchmark photos")
                for(i in 0 until images.length()) {
                    checkStop();bitmaps.add(bitmap(images.getJSONObject(i).getString("asset")))
                }
                val keys=(0 until models.length()).map { models.getJSONObject(it).getString("key") }
                val schedule=researchSchedule(keys)
                val scheduleJson=JSONArray()
                for(b in schedule) scheduleJson.put(JSONObject().put("block",b.index).put("model",b.model).put("pass",b.pass).put("position",b.position))
                write(File(session,"schedule.json"),JSONObject().put("blocks",scheduleJson))
                for(block in schedule) {
                    checkStop()
                    if(block.model in unavailable) {
                        write(File(session,"block_${block.index}.json"),JSONObject().put("status","skipped").put("block",block.index)
                            .put("model",block.model).put("reason",unavailable[block.model]));blocksDone++;continue
                    }
                    coolIfNeeded()
                    val spec=(0 until models.length()).map { models.getJSONObject(it) }.first { it.getString("key")==block.model }
                    update("benchmark","Block ${block.index} of 36: ${spec.getString("label")} (pass ${block.pass} of 6)",block.model)
                    Thread.sleep(500) // Let the progress screen settle before collecting block CPU counters.
                    benchmarkBlock(spec,block,bitmaps,images)
                    blocksDone++
                    update("benchmark","Completed $blocksDone of 36 blocks",block.model)
                }
                writeSummary()
                finish(if(unavailable.isEmpty()) "complete" else "complete_with_errors",
                    if(unavailable.isEmpty()) "Benchmark complete. Share the results ZIP." else "Finished with model errors. Share the ZIP for review.")
            } catch(e: ResearchStopped) {
                writeSummaryIfPossible();finish("interrupted",e.message ?: "Run stopped. Saved results are available to share.")
            } catch(t: Throwable) {
                write(File(session,"run_error.json"),JSONObject().put("error",t.stackTraceToString()))
                writeSummaryIfPossible();finish("error","The run could not finish. Saved results are available to share.")
            } finally {
                for(b in bitmaps) if(!b.isRecycled) b.recycle()
                running=false
                main.post { listener?.invoke(JSONObject(current)) }
            }
        }
    }

    fun stop() { stopRequested=true }
    private class ResearchStopped(message: String): Exception(message)
    private fun checkStop() {
        if(stopRequested) throw ResearchStopped("Run stopped by the user. Saved results are available to share.")
        if(!foreground || !app.getSystemService(PowerManager::class.java).isInteractive) {
            // Allow a brief Activity recreation; never time calls while the app is not visible.
            val deadline=SystemClock.elapsedRealtime()+1500
            while(!stopRequested && (!foreground || !app.getSystemService(PowerManager::class.java).isInteractive) && SystemClock.elapsedRealtime()<deadline) Thread.sleep(50)
            if(stopRequested || !foreground || !app.getSystemService(PowerManager::class.java).isInteractive)
                throw ResearchStopped("The benchmark left the foreground. Saved results are available; start a new run with the screen open.")
        }
        check(!Debug.isDebuggerConnected())
    }
    private fun create(spec: JSONObject,quality: Boolean): FrameDetector {
        val threshold=if(quality) .001f else .20f
        val cap=if(quality) 100 else Int.MAX_VALUE
        return when(spec.getString("key")) {
            "yolo" -> YoloDetector(app,spec.getString("asset"),threshold,cap)
            "mobilenet" -> MobileNetDetector(app,threshold,if(quality) 100 else -1)
            "yolo11n" -> Yolo11Detector(app,threshold,cap)
            "yolo26n","mixed","dynamic" -> Yolo26Detector(app,threshold,cap,spec.getString("asset"))
            else -> error("Unknown model")
        }
    }
    private fun validate(rows: List<DetectionResult>,threshold: Float) {
        for(row in rows) {
            val b=row.boundingBox
            check(row.className in pantographLabels && row.score.isFinite() && row.score in threshold..1f)
            check(listOf(b.left,b.top,b.right,b.bottom).all { it.isFinite() })
            check(b.area>0f && b.left>=0 && b.top>=0 && b.right<=640 && b.bottom<=640)
        }
    }
    private fun detections(rows: List<DetectionResult>)=JSONArray().apply {
        for(row in rows) {
            val b=row.boundingBox
            put(JSONObject().put("category_id",pantographLabels.indexOf(row.className)+1).put("class_name",row.className)
                .put("score",row.score).put("bbox",JSONArray(listOf(b.left,b.top,b.width,b.height))))
        }
    }
    private fun preflight(spec: JSONObject,images: JSONArray) {
        val key=spec.getString("key");update("checking","Checking ${spec.getString("label")}",key)
        val bmp=bitmap(images.getJSONObject(0).getString("asset"));val calls=JSONArray()
        try {
            create(spec,false).use { detector ->
                var reference: List<DetectionResult>?=null
                repeat(3) {
                    checkStop();val rows=detector.detect(bmp);validate(rows,.20f);check(!bmp.isRecycled)
                    val previous=reference
                    if(previous!=null) {
                        check(previous.size==rows.size) { "Repeated calls returned different detection counts" }
                        for((a,b) in previous.zip(rows)) check(a.className==b.className && abs(a.score-b.score)<=.00001 && calculateIoU(a.boundingBox,b.boundingBox)>=.999)
                    }
                    reference=rows;calls.put(detections(rows))
                }
            }
        } finally { bmp.recycle() }
        val report=JSONObject().put("status","passed").put("model",key).put("input_image_id",images.getJSONObject(0).getInt("id"))
            .put("repeated_calls",3).put("calls",calls).put("scope","execution, valid detections and same-device repeatability; not desktop numerical parity")
        if(key=="dynamic") {
            val source=asset("research/dynamic_input_f32.bin")
            val model=asset(spec.getString("asset"))
            Interpreter(direct(model),Interpreter.Options().setNumThreads(4).setUseNNAPI(false).setUseXNNPACK(true)).use { i ->
                check(i.getInputTensor(0).shape().contentEquals(intArrayOf(1,3,640,640)))
                check(i.getOutputTensor(0).shape().contentEquals(intArrayOf(1,300,6)))
                val input=direct(source);val output=ByteBuffer.allocateDirect(7200).order(ByteOrder.LITTLE_ENDIAN)
                i.run(input,output);output.rewind();val bytes=ByteArray(7200);output.get(bytes)
                val values=ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                val array=FloatArray(1800);values.get(array);check(array.all { it.isFinite() })
                for(k in array.indices step 6) check(array[k+4] in 0f..1f && array[k+5] in 0f..4f && array[k+5]==array[k+5].toInt().toFloat())
                File(session,"dynamic_fixture_output_f32.bin").writeBytes(bytes)
                report.put("desktop_parity","pending independent analysis").put("binary_input_sha256",sha(source))
                    .put("exact_fixture_output_sha256",sha(bytes))
            }
        }
        write(File(session,"preflight_$key.json"),report)
    }
    private fun quality(spec: JSONObject,images: JSONArray) {
        val records=JSONArray();val predictions=JSONArray();val key=spec.getString("key")
        create(spec,true).use { detector ->
            for(index in 0 until images.length()) {
                checkStop();val image=images.getJSONObject(index);val bmp=bitmap(image.getString("asset"))
                try {
                    val rows=detector.detect(bmp);validate(rows,.001f);check(rows.size<=100 && !bmp.isRecycled)
                    val decoded=detections(rows)
                    for(j in 0 until decoded.length()) predictions.put(JSONObject(decoded.getJSONObject(j).toString()).put("image_id",image.getInt("id")))
                    records.put(JSONObject().put("image_id",image.getInt("id")).put("file_name",image.getString("file_name"))
                        .put("detections",rows.size).put("status","ok"))
                } finally { if(!bmp.isRecycled) bmp.recycle() }
            }
        }
        write(File(session,"quality_$key.json"),JSONObject().put("model",key).put("score_floor",.001).put("max_results",100)
            .put("images",records).put("predictions",predictions).put("status","complete"))
    }
    private fun benchmarkBlock(spec: JSONObject,b: ResearchBlock,bitmaps: List<Bitmap>,images: JSONArray) {
        val records=JSONArray()
        val report=JSONObject().put("block",b.index).put("model",b.model).put("pass",b.pass).put("position",b.position)
            .put("before",conditions()).put("warmup_calls",10).put("records",records).put("status","running")
        try {
            create(spec,false).use { detector ->
                repeat(10) { checkStop();validate(detector.detect(bitmaps[it]),.20f) }
                report.put("after_warmup",conditions())
                for(index in bitmaps.indices) {
                    checkStop();val bmp=bitmaps[index]
                    val started=SystemClock.elapsedRealtimeNanos()
                    val rows=detector.detect(bmp)
                    val elapsed=SystemClock.elapsedRealtimeNanos()-started
                    validate(rows,.20f);check(!bmp.isRecycled && elapsed>0)
                    records.put(JSONObject().put("image_id",images.getJSONObject(index).getInt("id")).put("image_order",index+1)
                        .put("elapsed_ns",elapsed).put("detections",rows.size).put("status","ok"))
                }
            }
            report.put("status","complete")
        } catch(e: Exception) {
            report.put("status","interrupted").put("error",e.stackTraceToString());throw e
        } finally {
            report.put("after",conditions());write(File(session,"block_${b.index}.json"),report)
        }
    }
    private fun failModel(key: String,error: Throwable) {
        unavailable[key]=error.toString()
        write(File(session,"error_$key.json"),JSONObject().put("model",key).put("error",error.stackTraceToString()))
    }
    private fun coolIfNeeded() {
        var c=conditions()
        if(c.optInt("thermal_status",0)<2 && c.optDouble("battery_temperature_c",0.0)<40) return
        val history=JSONArray()
        while(c.optInt("thermal_status",0)>=2 || c.optDouble("battery_temperature_c",0.0)>=38) {
            update("cooling","Waiting for the phone to cool. The test will continue automatically.")
            history.put(c);write(File(session,"cooling_before_block_${blocksDone+1}.json"),JSONObject().put("snapshots",history))
            repeat(20) { checkStop();Thread.sleep(1000) };c=conditions()
        }
    }
    private fun conditions(): JSONObject {
        val battery=app.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED));val power=app.getSystemService(PowerManager::class.java)
        val temp=battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,Int.MIN_VALUE)
        return JSONObject().put("elapsed_realtime_ns",SystemClock.elapsedRealtimeNanos()).put("process_cpu_ms",android.os.Process.getElapsedCpuTime())
            .put("battery_temperature_c",if(temp==null || temp==Int.MIN_VALUE) JSONObject.NULL else temp/10.0)
            .put("battery_level",battery?.getIntExtra(BatteryManager.EXTRA_LEVEL,-1)).put("plugged",battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED,-1))
            .put("thermal_status",if(Build.VERSION.SDK_INT>=29) power.currentThermalStatus else JSONObject.NULL)
            .put("power_save_mode",power.isPowerSaveMode)
    }
    private fun device(mode: String): JSONObject {
        val info=ActivityManager.MemoryInfo();app.getSystemService(ActivityManager::class.java).getMemoryInfo(info)
        val displays=JSONArray()
        for(display in app.getSystemService(DisplayManager::class.java).displays)
            displays.put(JSONObject().put("id",display.displayId).put("name",display.name).put("mode",display.mode.toString()).put("state",display.state))
        return JSONObject().put("manufacturer",Build.MANUFACTURER).put("model",Build.MODEL).put("device",Build.DEVICE)
            .put("android",Build.VERSION.RELEASE).put("sdk",Build.VERSION.SDK_INT).put("fingerprint",Build.FINGERPRINT)
            .put("supported_abis",JSONArray(Build.SUPPORTED_ABIS.toList())).put("cpu_cores",Runtime.getRuntime().availableProcessors())
            .put("soc_model",if(Build.VERSION.SDK_INT>=31) Build.SOC_MODEL else JSONObject.NULL)
            .put("soc_manufacturer",if(Build.VERSION.SDK_INT>=31) Build.SOC_MANUFACTURER else JSONObject.NULL)
            .put("ram_bytes",info.totalMem).put("display_mode_selected",mode).put("displays",displays)
            .put("runtime",TensorFlowLite.runtimeVersion()).put("runtime_artifact","com.google.ai.edge.litert:litert:1.4.2")
            .put("mediapipe","tasks-vision:1.1.1").put("application_id",app.packageName).put("app_version",app.packageManager.getPackageInfo(app.packageName,0).versionName)
            .put("debuggable",false).put("started",conditions())
    }
    private fun writeSummaryIfPossible() { try { writeSummary() } catch(_: Exception) { } }
    private fun writeSummary() {
        val models=if(::protocol.isInitialized) protocol.getJSONArray("models") else JSONArray()
        val summaries=JSONArray();var measured=0
        for(i in 0 until models.length()) {
            val spec=models.getJSONObject(i);val key=spec.getString("key");val times=mutableListOf<Double>()
            var cpu=0L;var wall=0L;var completed=0
            for(f in session.listFiles()!!.filter { it.name.startsWith("block_") && it.extension=="json" }) {
                val block=JSONObject(f.readText())
                if(block.optString("model")!=key || block.optString("status")!="complete") continue
                val rows=block.getJSONArray("records");check(rows.length()==78);completed++
                for(j in 0 until rows.length()) times.add(rows.getJSONObject(j).getLong("elapsed_ns")/1e6)
                cpu+=block.getJSONObject("after").getLong("process_cpu_ms")-block.getJSONObject("before").getLong("process_cpu_ms")
                wall+=block.getJSONObject("after").getLong("elapsed_realtime_ns")-block.getJSONObject("before").getLong("elapsed_realtime_ns")
            }
            measured+=times.size
            val summary=JSONObject().put("key",key).put("label",spec.getString("label")).put("measurements",times.size)
                .put("completed_blocks",completed).put("size_bytes",spec.getLong("bytes")).put("error",unavailable[key] ?: JSONObject.NULL)
            if(times.isNotEmpty()) summary.put("median_ms",researchPercentile(times,.5)).put("mean_ms",times.average())
                .put("p95_ms",researchPercentile(times,.95)).put("process_cpu_percent_one_core",100*cpu.toDouble()/(wall/1e6))
            summaries.put(summary)
        }
        write(File(session,"summary.json"),JSONObject().put("run_id",runId).put("models",summaries).put("measured_calls_in_complete_blocks",measured)
            .put("expected_measured_calls",2808).put("cpu_scope","Whole Android block, including model load, warmup, validation and close; 100% equals one occupied core")
            .put("latency_scope","Ready Bitmap to final detections, not camera FPS").put("quality_AP","Compute from exported predictions using the supplied analysis script"))
    }
    private fun finish(status: String,message: String) {
        val state=JSONObject(current).put("status",status).put("message",message).put("running",false).put("model","")
        write(File(session,"state.json"),state);write(File(app.filesDir,"research/latest_state.json"),state)
        current=state.toString()
        try { exportSync() } catch(t: Throwable) { write(File(session,"export_error.json"),JSONObject().put("error",t.stackTraceToString())) }
    }
    private fun update(status: String,message: String,model: String="") {
        val state=JSONObject().put("run_id",runId).put("status",status).put("message",message).put("model",model)
            .put("running",running).put("blocks_completed",blocksDone).put("total_blocks",36)
        if(::session.isInitialized) write(File(session,"state.json"),state)
        write(File(app.filesDir,"research/latest_state.json"),state);current=state.toString()
        main.post { listener?.invoke(JSONObject(current)) }
    }
    fun export(context: Context,callback: (File?,String?) -> Unit) {
        if(running) { callback(null,"Wait for the run to stop before exporting.");return }
        app=context.applicationContext
        worker.execute { try { val f=exportSync();main.post { callback(f,null) } }
                         catch(t: Throwable) { main.post { callback(null,t.message ?: "Could not export results") } } }
    }
    private fun exportSync(): File {
        val latest=JSONObject(File(app.filesDir,"research/latest_state.json").readText())
        val id=latest.getString("run_id");check(researchSafeName(id))
        val folder=File(app.filesDir,"research/sessions/$id");check(folder.isDirectory)
        val exports=File(app.cacheDir,"research_exports").apply { mkdirs() }
        val target=File(exports,"YoloMiniResearch_$id.zip");val temp=File(exports,"$id.tmp")
        val sums=JSONObject()
        for(f in folder.listFiles()!!.filter { it.isFile && !it.name.endsWith(".tmp") && it.name!="checksums.json" }) sums.put(f.name,sha(f.readBytes()))
        write(File(folder,"checksums.json"),sums)
        ZipOutputStream(temp.outputStream()).use { z ->
            for(f in folder.listFiles()!!.filter { it.isFile && !it.name.endsWith(".tmp") }.sortedBy { it.name }) {
                check(researchSafeName(f.name));z.putNextEntry(ZipEntry(f.name));f.inputStream().use { it.copyTo(z) };z.closeEntry()
            }
        }
        check(temp.renameTo(target));return target
    }
    fun latestSummary(context: Context): JSONObject? = try {
        val state=JSONObject(File(context.filesDir,"research/latest_state.json").readText());val id=state.getString("run_id")
        check(researchSafeName(id));JSONObject(File(context.filesDir,"research/sessions/$id/summary.json").readText())
    } catch(_: Exception) { null }
    private fun bitmap(path: String): Bitmap=app.assets.open(path).use { BitmapFactory.decodeStream(it,null,BitmapFactory.Options().apply {
        inPreferredConfig=Bitmap.Config.ARGB_8888;inScaled=false
    }) }?.also { check(it.width==640 && it.height==640) } ?: error("Cannot decode bundled image")
    private fun asset(path: String)=app.assets.open(path).use { it.readBytes() }
    private fun direct(bytes: ByteArray)=ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.LITTLE_ENDIAN).apply { put(bytes);rewind() }
    private fun sha(bytes: ByteArray)=MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
    private fun hashAsset(path: String): String=app.assets.open(path).use { stream ->
        val md=MessageDigest.getInstance("SHA-256");val buffer=ByteArray(65536)
        while(true) { val count=stream.read(buffer);if(count<0) break;md.update(buffer,0,count) }
        md.digest().joinToString("") { "%02x".format(it) }
    }
    private fun write(file: File,json: JSONObject) {
        file.parentFile!!.mkdirs();val temp=File(file.parentFile,file.name+".tmp");temp.writeText(json.toString());check(temp.renameTo(file))
    }
}
