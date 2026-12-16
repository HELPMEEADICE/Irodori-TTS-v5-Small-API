"""Run from the project root against a local API. Uses only generated audio."""
import base64
import io
import json
import sys
from pathlib import Path

import requests
import soundfile as sf
from websockets.sync.client import connect
from api.emotion import caption

url = sys.argv[1].rstrip("/") if len(sys.argv)>1 else "http://127.0.0.1:9880"
s = requests.Session()
s.trust_env = False
folder = Path("outputs/emotion")
folder.mkdir(exist_ok=True, parents=True)
line = "今日は一緒に過ごせて、本当によかったよ。"
native = "/v1/irodori/synthesize"
speech = "/v1/audio/speech"


def call(path, **kwargs):
    r = s.request("GET" if "params" in kwargs else "POST", url+path, timeout=120, **kwargs)
    assert r.ok, r.text[:500]
    return r


def save(name, data):
    audio, rate = sf.read(io.BytesIO(data))
    assert rate==48000 and abs(audio).max()>.001
    (folder/(name+".wav")).write_bytes(data)
    print(name, len(audio)/rate, flush=True)
    return data


assert caption("不要生气")=="不要生气"
assert caption("calm and gentle")=="calm and gentle"
assert caption("温柔又开心")=="優しく柔らかな口調で、明るく嬉しそうに話す"
assert caption("开心，带着一点害羞")=="明るく嬉しそうに、少し照れくさそうに恥ずかしげに話す"
assert s.post(url+"/",json=dict(text=line, emotion_text=["sad"]),timeout=10).status_code==400
reference = folder/"reference.wav"
save("reference",call(native,json=dict(text="明日のライブに向けて、もう少しだけ一緒に練習しませんか？",
                                      voice_caption="若い女性の明るい声",seed=42)).content)
opts=dict(seed=42,refer_wav_path=str(reference.resolve()))
happy=save("happy",call("/",json=dict(opts,text=line,emotion_text="开心")).content)
sad=save("sad",call("/",params=dict(opts,text=line,emotion="难过")).content)
assert happy!=sad
assert happy==call(native,json=dict(opts,text=line,style_caption="明るく嬉しそうに話す")).content
assert sad==call(speech,json=dict(opts,input=line,instructions="悲しそうに沈んだ声で話す")).content
assert happy==call("/",data=dict(opts,text=line,emo_text="开心")).content
assert happy==call(native,json=dict(opts,text=line,emotion_text="难过",style_caption="明るく嬉しそうに話す")).content
save("shy",call(speech,json=dict(opts,input=line,emotion_text="开心，带着一点害羞")).content)
r=call(speech,json=dict(text=line,voice="example",emotion_text="温柔",seed=42))
audio_id=r.json()["output"]["audio"]["id"]
assert sf.info(io.BytesIO(s.get(url+"/v1/audio/"+audio_id,timeout=10).content)).samplerate==24000
r=call(speech,json=dict(opts,input="こんにちは！また会えたね。",stream=True,emotion_text="开心"))
assert r.headers["X-TTS-Segments"]=="2" and r.content.startswith(b"RIFF")
with connect(url.replace("http:","ws:")+"/api-ws/v1/realtime") as ws:
    def recv():
        return json.loads(ws.recv(timeout=60))
    assert recv()["type"]=="session.created"
    ws.send(json.dumps(dict(type="session.update",session=dict(continuous=True,voice="example",
        response_format="pcm",sample_rate=24000,emotion_text="有点难过"))))
    assert recv()["type"]=="session.updated"
    ws.send(json.dumps(dict(type="input_text_buffer.append",text="また明日ね。")))
    ws.send('{"type":"session.finish"}')
    assert base64.b64decode(recv()["delta"])
    assert recv()["type"]=="response.done"
print("PASS")
