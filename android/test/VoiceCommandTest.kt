package com.louistrls.yolomini

import org.junit.Assert.*
import org.junit.Test

class VoiceCommandTest {
    @Test
    fun parsesVoskResultIntoCommand() {
        assertEquals(VoiceCommand.NEXT, VoiceCommand.fromVoskResult("{\n  \"text\" : \"next step\"\n}"))
        assertEquals(VoiceCommand.PREVIOUS, VoiceCommand.fromVoskResult("{\"text\":\"go back\"}"))
        assertEquals(VoiceCommand.FILTER_OFF, VoiceCommand.fromVoskResult("{\"text\" : \"  Filter   OFF \"}"))
    }

    @Test
    fun rejectsEmptyUnknownAndPartialUtterances() {
        assertNull(VoiceCommand.fromVoskResult("{\"text\" : \"\"}"))
        assertNull(VoiceCommand.fromVoskResult("{\"text\" : \"[unk]\"}"))
        // Ordinary speech containing a command word must not trigger it.
        assertNull(VoiceCommand.fromVoskResult("{\"text\" : \"[unk] next [unk]\"}"))
        assertNull(VoiceCommand.fromVoskResult("{\"partial\" : \"next\"}"))
    }

    @Test
    fun grammarContainsEveryPhraseOnceAndUnknown() {
        val grammar = VoiceCommand.grammarJson()
        val phrases = VoiceCommand.entries.flatMap { it.phrases }
        assertEquals(phrases.size, phrases.toSet().size)
        phrases.forEach { assertTrue(it, grammar.contains("\"$it\"")) }
        assertTrue(grammar.startsWith("[") && grammar.endsWith("\"[unk]\"]"))
    }
}
