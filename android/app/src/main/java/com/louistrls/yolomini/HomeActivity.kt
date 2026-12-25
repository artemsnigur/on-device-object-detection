package com.louistrls.yolomini

import android.content.Intent
import android.os.Bundle
import android.widget.Button
import androidx.appcompat.app.AppCompatActivity

class HomeActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_home)

        findViewById<Button>(R.id.benchmarkButton).setOnClickListener {
            startActivity(Intent(this, ResearchBenchmarkActivity::class.java))
        }
        findViewById<Button>(R.id.voiceBenchmarkButton).setOnClickListener {
            startActivity(Intent(this, VoiceBenchmarkActivity::class.java))
        }
        val startButton = findViewById<Button>(R.id.startButton)
        startButton.setOnClickListener {
            val intent = Intent(this, MainActivity::class.java)
            startActivity(intent)
            finish()
        }
    }
}