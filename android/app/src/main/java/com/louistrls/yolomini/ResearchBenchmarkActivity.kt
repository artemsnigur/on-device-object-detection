package com.louistrls.yolomini

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.res.ColorStateList
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

/** English-only participant interface. Camera access is not required for bundled-photo tests. */
@SuppressLint("SetTextI18n")
class ResearchBenchmarkActivity: AppCompatActivity() {
    private lateinit var start: Button
    private lateinit var stop: Button
    private lateinit var share: Button
    private lateinit var save: Button
    private lateinit var status: TextView
    private lateinit var summary: TextView
    private lateinit var progress: ProgressBar
    private lateinit var connection: RadioGroup
    private var exportFile: File?=null
    private val io=Executors.newSingleThreadExecutor()
    private val phoneId=View.generateViewId()
    private val glassesId=View.generateViewId()
    private val createDocument=registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        val file=exportFile
        if(uri!=null && file!=null) io.execute {
            try {
                requireNotNull(contentResolver.openOutputStream(uri)).use { output -> file.inputStream().use { it.copyTo(output) } }
                runOnUiThread { Toast.makeText(this,"Results ZIP saved",Toast.LENGTH_LONG).show() }
            } catch(e: Exception) { runOnUiThread { Toast.makeText(this,"Could not save the ZIP: ${e.message}",Toast.LENGTH_LONG).show() } }
        }
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        savedInstanceState?.getString("pending_export_name")?.let { name ->
            if(researchSafeName(name)) exportFile=File(cacheDir,"research_exports/$name").takeIf { it.isFile }
        }
        val root=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL;setPadding(dp(20),dp(16),dp(20),dp(24));setBackgroundColor(Color.rgb(18,25,36)) }
        val scroll=ScrollView(this).apply { isFillViewport=true;addView(root) }
        setContentView(scroll)
        ViewCompat.setOnApplyWindowInsetsListener(scroll) { view,insets ->
            val bars=insets.getInsets(WindowInsetsCompat.Type.systemBars());view.setPadding(bars.left,bars.top,bars.right,bars.bottom);insets
        }
        root.addView(label("Model benchmark",25f,true))
        root.addView(label("Six models on the same 78 photos",15f))
        root.addView(label("${Build.MANUFACTURER} ${Build.MODEL}  |  Android ${Build.VERSION.RELEASE}",13f))
        root.addView(label("Choose the setup for the next run",14f,true).apply { setPadding(0,dp(18),0,dp(4)) })
        connection=RadioGroup(this).apply { orientation=RadioGroup.HORIZONTAL }
        for((id,title) in listOf(phoneId to "Phone only",glassesId to "BT-40 connected")) {
            connection.addView(RadioButton(this).apply {
                this.id=id;text=title;textSize=14f;setTextColor(Color.WHITE);buttonTintList=ColorStateList.valueOf(Color.rgb(154,194,255))
            },LinearLayout.LayoutParams(0,LinearLayout.LayoutParams.WRAP_CONTENT,1f))
        }
        connection.check(if(getPreferences(MODE_PRIVATE).getString("display_mode","phone_only")=="bt40_connected") glassesId else phoneId)
        connection.setOnCheckedChangeListener { _,id -> getPreferences(MODE_PRIVATE).edit().putString("display_mode",if(id==glassesId) "bt40_connected" else "phone_only").apply() }
        root.addView(connection)
        root.addView(label("Run Phone only first. You can repeat with the BT-40 connected. Keep this screen open and the phone unlocked.",14f))
        start=button("Start benchmark",true) {
            requestedOrientation=ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
            ResearchBenchmarkRunner.start(this,if(connection.checkedRadioButtonId==glassesId) "bt40_connected" else "phone_only")
        }
        root.addView(start)
        stop=button("Stop run") { ResearchBenchmarkRunner.stop();status.text="Stopping after the current image. Results will be saved." }
        root.addView(stop)
        progress=ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal).apply { max=36 }
        root.addView(progress,LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT,dp(16)).apply { topMargin=dp(12);bottomMargin=dp(8) })
        status=label("Ready. The test runs offline and needs no camera permission.",15f)
        root.addView(status)
        share=button("Share results") { export { file ->
            val uri=FileProvider.getUriForFile(this,"$packageName.research.files",file)
            val send=Intent(Intent.ACTION_SEND).apply {
                type="application/zip";putExtra(Intent.EXTRA_STREAM,uri)
                clipData=ClipData.newRawUri("Benchmark results",uri);addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(send,"Share benchmark results"))
        } }
        root.addView(share)
        save=button("Save results ZIP") { export { file -> createDocument.launch(file.name) } }
        root.addView(save)
        summary=label("Models\nOriginal YOLO INT8\nMobileNet FP32\nYOLO11n FP32\nYOLO26n FP32\nYOLO26n INT8 mixed\nYOLO26n dynamic INT8",14f)
        root.addView(summary)
        root.addView(label("Processing time measures a ready image through final detections. It is not camera FPS. The ZIP includes predictions for independent quality evaluation.",12f))
    }
    override fun onResume() {
        super.onResume();ResearchBenchmarkRunner.foreground=true
        ResearchBenchmarkRunner.observe(this) { render(it) }
    }
    override fun onPause() {
        ResearchBenchmarkRunner.foreground=false;ResearchBenchmarkRunner.observe(this,null)
        super.onPause()
    }
    private fun render(state: JSONObject) {
        val active=ResearchBenchmarkRunner.running
        start.isEnabled=!active;stop.isEnabled=active
        for(i in 0 until connection.childCount) connection.getChildAt(i).isEnabled=!active
        val hasResult=state.optString("run_id").isNotEmpty()
        share.isEnabled=hasResult && !active;save.isEnabled=hasResult && !active
        status.text=state.optString("message","Ready. Start the offline benchmark when the phone is cool.")
        val phase=state.optString("status")
        progress.isIndeterminate=active && phase!="benchmark"
        if(!progress.isIndeterminate) progress.progress=state.optInt("blocks_completed",0)
        if(active) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if(!active) {
            val results=ResearchBenchmarkRunner.latestSummary(this)
            if(results!=null) {
                val rows=results.getJSONArray("models");val text=StringBuilder("Last run results\n\n")
                for(i in 0 until rows.length()) {
                    val row=rows.getJSONObject(i)
                    text.append(row.getString("label")).append('\n')
                    if(row.has("median_ms")) text.append(String.format(Locale.US,"Median %.2f ms   p95 %.2f ms\n%d of 468 measurements\n\n",row.getDouble("median_ms"),row.getDouble("p95_ms"),row.getInt("measurements")))
                    else text.append("No completed timing block. See the ZIP for details.\n\n")
                }
                text.append("Run: ").append(state.optString("run_id"));summary.text=text.toString()
            }
        }
    }
    private fun export(action: (File) -> Unit) {
        share.isEnabled=false;save.isEnabled=false
        ResearchBenchmarkRunner.export(this) { file,error ->
            share.isEnabled=true;save.isEnabled=true
            if(file!=null) { exportFile=file;action(file) }
            else Toast.makeText(this,error ?: "No saved results",Toast.LENGTH_LONG).show()
        }
    }
    private fun label(value: String,size: Float,bold: Boolean=false)=TextView(this).apply {
        text=value;textSize=size;setTextColor(if(size<=13) Color.rgb(185,200,220) else Color.WHITE)
        if(bold) setTypeface(typeface,android.graphics.Typeface.BOLD)
        setPadding(0,dp(5),0,dp(7))
    }
    private fun button(value: String,primary: Boolean=false,action: () -> Unit)=Button(this).apply {
        text=value;textSize=15f;isAllCaps=false
        backgroundTintList=ColorStateList.valueOf(if(primary) Color.rgb(160,199,255) else Color.rgb(54,70,91))
        setTextColor(if(primary) Color.rgb(15,30,48) else Color.WHITE)
        layoutParams=LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT,dp(52)).apply { topMargin=dp(5) }
        setOnClickListener { action() }
    }
    private fun dp(value: Int)=(value*resources.displayMetrics.density).toInt()
    override fun onSaveInstanceState(outState: Bundle) {
        exportFile?.let { outState.putString("pending_export_name",it.name) }
        super.onSaveInstanceState(outState)
    }
    override fun onDestroy() { io.shutdown();super.onDestroy() }
}
