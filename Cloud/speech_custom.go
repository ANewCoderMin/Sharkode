package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/gorilla/websocket"
)

const customSpeechMaxBytes = 90 * 32000

func customSpeechWAV(pcm []byte) []byte {
	wave := make([]byte, 44+len(pcm))
	copy(wave[0:4], "RIFF")
	binary.LittleEndian.PutUint32(wave[4:8], uint32(36+len(pcm)))
	copy(wave[8:12], "WAVE")
	copy(wave[12:16], "fmt ")
	binary.LittleEndian.PutUint32(wave[16:20], 16)
	binary.LittleEndian.PutUint16(wave[20:22], 1) // PCM
	binary.LittleEndian.PutUint16(wave[22:24], 1) // mono
	binary.LittleEndian.PutUint32(wave[24:28], 16000)
	binary.LittleEndian.PutUint32(wave[28:32], 32000)
	binary.LittleEndian.PutUint16(wave[32:34], 2)
	binary.LittleEndian.PutUint16(wave[34:36], 16)
	copy(wave[36:40], "data")
	binary.LittleEndian.PutUint32(wave[40:44], uint32(len(pcm)))
	copy(wave[44:], pcm)
	return wave
}

func (g *gateway) streamCustomSpeech(w http.ResponseWriter, r *http.Request, mode speechMode) {
	pilot := mode != phoneSpeech
	endpoint := strings.TrimSpace(os.Getenv("CUSTOM_STT_URL"))
	key := strings.TrimSpace(os.Getenv("CUSTOM_STT_KEY"))
	options := [][2]string{
		{"model", strings.TrimSpace(os.Getenv("CUSTOM_STT_MODEL"))},
		{"language", strings.TrimSpace(os.Getenv("CUSTOM_STT_LANGUAGE"))},
		{"prompt", strings.TrimSpace(os.Getenv("CUSTOM_STT_PROMPT"))},
	}
	u, err := url.Parse(endpoint)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		w.WriteHeader(503)
		return
	}
	if !websocket.IsWebSocketUpgrade(r) {
		w.WriteHeader(400)
		return
	}
	select {
	case g.requests <- struct{}{}:
		defer func() { <-g.requests }()
	default:
		w.WriteHeader(429)
		return
	}
	client, err := (&websocket.Upgrader{HandshakeTimeout: 5 * time.Second}).Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer client.Close()
	send := func(reply map[string]any) {
		client.SetWriteDeadline(time.Now().Add(3 * time.Second))
		_ = client.WriteJSON(reply)
	}
	fail := func(message string) {
		send(map[string]any{"done": true, "text": "", "error": message})
	}
	if !pilot && !g.publicBudget(r, "live-speech", 40, time.Minute) {
		fail("语音请求较频繁，请稍后再试。")
		return
	}
	// Anonymous pilot trials remain disabled unless explicitly enabled.
	if mode == pilotGuest {
		limit, err := strconv.Atoi(os.Getenv("PULSE_PILOT_SPEECH_DAILY_LIMIT"))
		day := time.Now().In(time.FixedZone("Asia/Shanghai", 8*3600)).Format("2006-01-02")
		if err != nil || limit < 1 {
			fail("免登录听写暂未开放，可切换到本机听写。")
			return
		}
		if err := g.reserveSpeechCount("pilot-asr-"+day, limit); err != nil {
			if err == errSpeechMonthlyLimit {
				fail("今日访客试用已用完，绑定手机后可继续云端听写，或使用本机听写。")
			} else {
				fail("免登录听写暂不可用，可切换到本机听写。")
			}
			return
		}
	}

	client.SetReadLimit(8192)
	client.SetReadDeadline(time.Now().Add(100 * time.Second))
	var pcm bytes.Buffer
	for {
		kind, b, err := client.ReadMessage()
		if err != nil {
			if ne, ok := err.(interface{ Timeout() bool }); ok && ne.Timeout() {
				fail("语音接收超时，请重试。")
			}
			// A cancelled recording must not be sent to the provider.
			return
		}
		if kind == websocket.TextMessage {
			if string(b) == "finish" {
				break
			}
			fail("语音数据格式错误，请重试。")
			return
		}
		if kind != websocket.BinaryMessage || len(b)%2 != 0 {
			fail("语音数据格式错误，请重试。")
			return
		}
		if pcm.Len()+len(b) > customSpeechMaxBytes {
			fail("语音时长超过限制，请缩短后重试。")
			return
		}
		pcm.Write(b)
	}
	if pcm.Len() == 0 {
		send(map[string]any{"text": "", "done": true})
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()
	// Hijacked connections do not cancel the request context when the client leaves.
	client.SetReadDeadline(time.Now().Add(30 * time.Second))
	go func() {
		for {
			if _, _, err := client.ReadMessage(); err != nil {
				cancel()
				return
			}
		}
	}()

	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	header := make(textproto.MIMEHeader)
	header.Set("Content-Disposition", `form-data; name="file"; filename="speech.wav"`)
	header.Set("Content-Type", "audio/wav")
	part, err := form.CreatePart(header)
	if err == nil {
		_, err = part.Write(customSpeechWAV(pcm.Bytes()))
	}
	for _, option := range options {
		if err == nil && option[1] != "" {
			err = form.WriteField(option[0], option[1])
		}
	}
	if err == nil {
		err = form.Close()
	}
	if err != nil {
		fail("无法生成语音识别请求，请重试。")
		return
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, &body)
	if err != nil {
		fail("语音服务配置无效，请检查服务端设置。")
		return
	}
	req.Header.Set("Content-Type", form.FormDataContentType())
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	httpClient := http.Client{
		Timeout:       30 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		fail("暂时无法连接语音识别服务，请稍后再试。")
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		fail(fmt.Sprintf("语音识别服务请求失败（HTTP %d），请稍后再试。", resp.StatusCode))
		return
	}
	const maxResponse = 1 << 20
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxResponse+1))
	var result struct {
		Text *string `json:"text"`
	}
	if err != nil || len(data) > maxResponse || json.Unmarshal(data, &result) != nil || result.Text == nil {
		fail("语音识别服务返回了无效的结果，请稍后再试。")
		return
	}
	text := strings.TrimSpace(*result.Text)
	send(map[string]any{"text": text, "done": true})
}
