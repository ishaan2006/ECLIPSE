/* S3CHAT: keypad input and fixed mock response, with optional CHATKEY scripted input. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/getcsc.h>
#include <ti/screen.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define INPUT_CAPACITY 48
#define TRANSCRIPT_CAPACITY 112
static char input_buffer[INPUT_CAPACITY];
static char transcript[TRANSCRIPT_CAPACITY];
static unsigned int transcript_length;
static const volatile uint8_t *scripted_keys;
static unsigned int scripted_count;
static unsigned int scripted_index;
static bool normal_style;
static bool brief_reply;

static uint32_t fnv1a(const char *bytes, unsigned int count) {
    uint32_t hash = 0x811C9DC5u;
    for (unsigned int i = 0; i < count; ++i) hash = (hash ^ (uint8_t)bytes[i]) * 0x01000193u;
    return hash;
}

static void append_transcript(const char *text) {
    while (*text && transcript_length + 1 < TRANSCRIPT_CAPACITY) transcript[transcript_length++] = *text++;
    transcript[transcript_length] = '\0';
}

static void redraw(void) {
    os_ClrHome();
    os_PutStrFull("ECLIPSE CHAT"); os_NewLine();
    os_PutStrFull("Mock reply: Hello."); os_NewLine();
    os_PutStrFull(normal_style ? "Style: NORMAL" : "Style: STE"); os_NewLine();
    os_PutStrFull(brief_reply ? "Reply: SHORT" : "Reply: DETAIL"); os_NewLine();
    os_PutStrFull("Type text, Enter sends"); os_NewLine();
    os_PutStrFull("Alpha locks letters"); os_NewLine();
    os_PutStrFull("Del backspaces; Clear exits"); os_NewLine();
    os_PutStrFull("Input: "); os_PutStrFull(input_buffer); os_NewLine();
    os_PutStrFull(transcript);
}

static int next_script_character(void) {
    if (scripted_index >= scripted_count) return -1;
    return scripted_keys[++scripted_index];
}

static int alpha_character_for_key(uint8_t key) {
    switch (key) {
        case 0x0B: return 'W'; case 0x0C: return 'R'; case 0x0D: return 'M'; case 0x0E: return 'H';
        case 0x12: return 'V'; case 0x13: return 'Q'; case 0x14: return 'L'; case 0x15: return 'G';
        case 0x1A: return 'Z'; case 0x1B: return 'U'; case 0x1C: return 'P'; case 0x1D: return 'K';
        case 0x1E: return 'F'; case 0x1F: return 'C'; case 0x22: return 'Y'; case 0x23: return 'T';
        case 0x24: return 'O'; case 0x25: return 'J'; case 0x26: return 'E'; case 0x27: return 'B';
        case 0x2A: return 'X'; case 0x2B: return 'S'; case 0x2C: return 'N'; case 0x2D: return 'I';
        case 0x2E: return 'D'; case 0x2F: return 'A';
        default: return -2;
    }
}

static int next_key_character(bool *alpha_lock) {
    uint8_t key = os_GetCSC();
    if (!key) return -2;
    if (key == sk_Clear) return -1;
    if (key == sk_Alpha) { *alpha_lock = !*alpha_lock; return -2; }
    if (key == sk_Enter) return '\n';
    if (key == sk_Del) return '\b';
    if (key == sk_Graph) return 0x100;
    if (key == sk_Trace) return 0x101;
    if (key == sk_Zoom) return 0x102;
    if (key == sk_Window) return 0x103;
    if (*alpha_lock) return alpha_character_for_key(key);
    if (key == sk_0) return '0';
    if (key == sk_1) return '1';
    if (key == sk_2) return '2';
    if (key == sk_3) return '3';
    if (key == sk_4) return '4';
    if (key == sk_5) return '5';
    if (key == sk_6) return '6';
    if (key == sk_7) return '7';
    if (key == sk_8) return '8';
    if (key == sk_9) return '9';
    if (key == sk_Add) return '+';
    if (key == sk_Sub || key == sk_Chs) return '-';
    if (key == sk_Mul) return '*';
    if (key == sk_Div) return '/';
    if (key == sk_LParen) return '(';
    if (key == sk_RParen) return ')';
    return -2;
}

static void submit(void) {
    if (!input_buffer[0]) return;
    append_transcript("U:"); append_transcript(input_buffer); append_transcript("|B:HELLO.");
    input_buffer[0] = '\0';
}

int main(void) {
    bool scripted = find_archived_appvar_payload("CHATKEY", &scripted_keys);
    if (scripted) {
        scripted_count = scripted_keys[0];
        if (scripted_count >= INPUT_CAPACITY) eclipse_fatal_error("CHATKEY too long", scripted_count);
    }
    bool alpha_lock = false;
    redraw();
    while (true) {
        int character = scripted ? next_script_character() : next_key_character(&alpha_lock);
        if (character == -1) break;
        if (character == -2) continue;
        if (character == 0x100) { normal_style = true; redraw(); continue; }
        if (character == 0x101) { normal_style = false; redraw(); continue; }
        if (character == 0x102) { brief_reply = true; redraw(); continue; }
        if (character == 0x103) { brief_reply = false; redraw(); continue; }
        if (character == '\n') submit();
        else if (character == '\b') { unsigned int n = (unsigned int)strlen(input_buffer); if (n) input_buffer[n - 1] = '\0'; }
        else if (character >= 'a' && character <= 'z') {
            unsigned int n = (unsigned int)strlen(input_buffer);
            if (n + 1 < INPUT_CAPACITY) { input_buffer[n] = (char)(character - 'a' + 'A'); input_buffer[n + 1] = '\0'; }
        } else if (character >= 'A' && character <= 'Z') {
            unsigned int n = (unsigned int)strlen(input_buffer);
            if (n + 1 < INPUT_CAPACITY) { input_buffer[n] = (char)character; input_buffer[n + 1] = '\0'; }
        } else if (character >= ' ' && character <= '~') {
            unsigned int n = (unsigned int)strlen(input_buffer);
            if (n + 1 < INPUT_CAPACITY) { input_buffer[n] = (char)character; input_buffer[n + 1] = '\0'; }
        }
        redraw();
        if (scripted && scripted_index >= scripted_count) break;
    }
    eclipse_result_block_begin();
    eclipse_result_block_record("text_bytes", transcript_length);
    eclipse_result_block_record("text_fnv1a32", fnv1a(transcript, transcript_length));
    eclipse_result_block_record("alpha_lock", alpha_lock);
    eclipse_result_block_record("scripted", scripted);
    eclipse_result_block_record("normal_style", normal_style);
    eclipse_result_block_record("brief_reply", brief_reply);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
