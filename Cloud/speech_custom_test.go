package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func checkCustomWAV(t *testing.T, wav, pcm []byte) {
	t.Helper()
	if len(wav) != 44+len(pcm) {
		t.Errorf("WAV length = %d, want %d", len(wav), 44+len(pcm))
		return
	}
	for offset, tag := range map[int]string{0: "RIFF", 8: "WAVE", 12: "fmt ", 36: "data"} {
		if got := string(wav[offset : offset+4]); got != tag {
			t.Errorf("WAV tag at %d = %q, want %q", offset, got, tag)
		}
	}
	le := binary.LittleEndian
	if le.Uint32(wav[4:8]) != uint32(len(wav)-8) ||
		le.Uint32(wav[16:20]) != 16 ||
		le.Uint16(wav[20:22]) != 1 ||
		le.Uint16(wav[22:24]) != 1 ||
		le.Uint32(wav[24:28]) != 16000 ||
		le.Uint32(wav[28:32]) != 32000 ||
		le.Uint16(wav[32:34]) != 2 ||
		le.Uint16(wav[34:36]) != 16 ||
		le.Uint32(wav[40:44]) != uint32(len(pcm)) {
		t.Errorf("invalid WAV header: % x", wav[:44])
	}
	if !bytes.Equal(wav[44:], pcm) {
		t.Error("WAV payload differs from PCM")
	}
}

func TestCustomSpeechWAV(t *testing.T) {
	pcm := []byte{0, 1, 2, 3, 255, 127}
	checkCustomWAV(t, customSpeechWAV(pcm), pcm)
}

type customSpeechFixture struct {
	g      *gateway
	server *httptest.Server
	token  string
}

func newCustomSpeechFixture(t *testing.T, endpoint string) *customSpeechFixture {
	t.Helper()
	for _, name := range []string{
		"DASHSCOPE_API_KEY", "PULSE_DASHSCOPE_WORKSPACE",
		"CUSTOM_STT_KEY", "CUSTOM_STT_MODEL", "CUSTOM_STT_LANGUAGE", "CUSTOM_STT_PROMPT",
	} {
		t.Setenv(name, "")
	}
	t.Setenv("CUSTOM_STT_URL", endpoint)
	// Custom providers must not depend on the DashScope monthly allowance.
	t.Setenv("PULSE_SPEECH_MONTHLY_LIMIT", "0")
	g := &gateway{dir: t.TempDir(), signing: random(32), requests: make(chan struct{}, 2)}
	c := credential{Salt: random(16), Hash: random(32)}
	b, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(g.dir, "user-reader"), b, 0600); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(g.liveSpeech))
	t.Cleanup(server.Close)
	return &customSpeechFixture{g: g, server: server, token: g.issue("reader", c, "mobile", time.Hour)}
}

func (f *customSpeechFixture) send(t *testing.T, pcm []byte) map[string]any {
	t.Helper()
	url := "ws" + strings.TrimPrefix(f.server.URL, "http") + "/v1/speech/live"
	conn, _, err := websocket.DefaultDialer.Dial(url, http.Header{"Authorization": {"Bearer " + f.token}})
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	for len(pcm) > 0 {
		n := min(3200, len(pcm))
		if err := conn.WriteMessage(websocket.BinaryMessage, pcm[:n]); err != nil {
			t.Fatal(err)
		}
		pcm = pcm[n:]
	}
	if err := conn.WriteMessage(websocket.TextMessage, []byte("finish")); err != nil {
		t.Fatal(err)
	}
	var reply map[string]any
	if err := conn.ReadJSON(&reply); err != nil {
		t.Fatal(err)
	}
	return reply
}

func TestCustomSpeechProviders(t *testing.T) {
	pcm := make([]byte, 6404)
	for i := range pcm {
		pcm[i] = byte(i)
	}
	for _, tc := range []struct {
		name, path, key string
		fields          map[string]string
	}{
		{name: "DeepSeek", path: "/v1/tools/asr", key: "test-deepseek-key", fields: map[string]string{}},
		{name: "OpenAI", path: "/v1/audio/transcriptions", key: "test-openai-key", fields: map[string]string{"model": "whisper-1", "language": "zh", "prompt": "Sharkode, Docker"}},
		{name: "local without key", path: "/v1/audio/transcriptions", fields: map[string]string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != http.MethodPost || r.URL.Path != tc.path {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				}
				wantAuth := ""
				if tc.key != "" {
					wantAuth = "Bearer " + tc.key
				}
				if got := r.Header.Get("Authorization"); got != wantAuth {
					t.Error("unexpected Authorization header")
				}
				if err := r.ParseMultipartForm(1 << 20); err != nil {
					t.Error(err)
					w.WriteHeader(400)
					return
				}
				defer r.MultipartForm.RemoveAll()
				fields := make(map[string]string)
				for name, values := range r.MultipartForm.Value {
					if len(values) != 1 {
						t.Errorf("unexpected number of values for %s", name)
					}
					fields[name] = values[0]
				}
				if !reflect.DeepEqual(fields, tc.fields) {
					t.Errorf("form fields = %#v, want %#v", fields, tc.fields)
				}
				file, header, err := r.FormFile("file")
				if err != nil {
					t.Error(err)
					w.WriteHeader(400)
					return
				}
				defer file.Close()
				if header.Filename != "speech.wav" {
					t.Errorf("filename = %q", header.Filename)
				}
				wav, err := io.ReadAll(file)
				if err != nil {
					t.Error(err)
				}
				checkCustomWAV(t, wav, pcm)
				io.WriteString(w, "{\"text\":\"  查看 Docker 日志。 \",\"request_id\":\"test\"}")
			}))
			defer upstream.Close()
			f := newCustomSpeechFixture(t, upstream.URL+tc.path)
			t.Setenv("CUSTOM_STT_KEY", tc.key)
			t.Setenv("CUSTOM_STT_MODEL", tc.fields["model"])
			t.Setenv("CUSTOM_STT_LANGUAGE", tc.fields["language"])
			t.Setenv("CUSTOM_STT_PROMPT", tc.fields["prompt"])
			got := f.send(t, pcm)
			want := map[string]any{"text": "查看 Docker 日志。", "done": true}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("reply = %#v, want %#v", got, want)
			}
			if calls.Load() != 1 {
				t.Errorf("upstream calls = %d, want 1", calls.Load())
			}
		})
	}
}

func TestCustomSpeechEmptyAudio(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(500)
	}))
	defer upstream.Close()
	f := newCustomSpeechFixture(t, upstream.URL)
	got := f.send(t, nil)
	want := map[string]any{"text": "", "done": true}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("reply = %#v, want %#v", got, want)
	}
	if calls.Load() != 0 {
		t.Error("empty audio was sent upstream")
	}
}

func TestCustomSpeechUpstreamErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{"server error", 500, "private upstream detail test-secret-key", "语音识别服务请求失败（HTTP 500），请稍后再试。"},
		{"invalid JSON", 200, "not json", "语音识别服务返回了无效的结果，请稍后再试。"},
		{"missing text", 200, "{}", "语音识别服务返回了无效的结果，请稍后再试。"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				io.WriteString(w, tc.body)
			}))
			defer upstream.Close()
			f := newCustomSpeechFixture(t, upstream.URL)
			t.Setenv("CUSTOM_STT_KEY", "test-secret-key")
			got := f.send(t, make([]byte, 3200))
			want := map[string]any{"text": "", "done": true, "error": tc.want}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("reply = %#v, want %#v", got, want)
			}
		})
	}
}

func TestCustomSpeechAccessAndLimits(t *testing.T) {
	f := newCustomSpeechFixture(t, "http://127.0.0.1:1")
	for _, tc := range []struct {
		name, token string
		full        bool
		status      int
	}{
		{"unauthenticated", "", false, 401},
		{"not websocket", f.token, false, 400},
		{"busy", f.token, true, 429},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.full {
				f.g.requests <- struct{}{}
				f.g.requests <- struct{}{}
				defer func() { <-f.g.requests; <-f.g.requests }()
			}
			r := httptest.NewRequest(http.MethodGet, "/v1/speech/live", nil)
			if tc.token != "" {
				r.Header.Set("Authorization", "Bearer "+tc.token)
			}
			if tc.full {
				r.Header.Set("Connection", "Upgrade")
				r.Header.Set("Upgrade", "websocket")
			}
			w := httptest.NewRecorder()
			f.g.liveSpeech(w, r)
			if w.Code != tc.status {
				t.Errorf("status = %d, want %d", w.Code, tc.status)
			}
		})
	}
	for i := 0; i < 40; i++ {
		r := httptest.NewRequest(http.MethodGet, "/", nil)
		r.RemoteAddr = "127.0.0.1:1234"
		f.g.publicBudget(r, "live-speech", 40, time.Minute)
	}
	got := f.send(t, nil)
	want := map[string]any{"text": "", "done": true, "error": "语音请求较频繁，请稍后再试。"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("rate-limited reply = %#v", got)
	}
	t.Setenv("CUSTOM_STT_URL", "  ")
	t.Setenv("PULSE_SPEECH_MONTHLY_LIMIT", "")
	r := httptest.NewRequest(http.MethodGet, "/", nil)
	w := httptest.NewRecorder()
	f.g.streamSpeech(w, r, phoneSpeech)
	if w.Code != 503 {
		t.Errorf("default DashScope path status = %d, want 503", w.Code)
	}
}
