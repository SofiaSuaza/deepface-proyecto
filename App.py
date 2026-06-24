from flask import Flask, request, jsonify, render_template_string
from analyzer import analyze_from_bytes
import traceback

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB máx

HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DeepFace — Análisis Facial</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0a0c16;
    --surface:rgba(255,255,255,0.035);
    --surface-strong:rgba(255,255,255,0.05);
    --border:rgba(139,127,232,0.22);
    --accent:#8b7fe8;
    --accent-2:#5eead4;
    --text:#eceaf7;
    --muted:#7d7aa8;
    --danger:#f87171;
  }
  *{box-sizing:border-box;}
  html,body{margin:0;height:100%;}
  body{
    min-height:100vh;
    background:var(--bg);
    background-image:
      radial-gradient(circle at 12% 8%, rgba(139,127,232,0.20), transparent 38%),
      radial-gradient(circle at 88% 18%, rgba(94,234,212,0.14), transparent 42%),
      radial-gradient(circle at 50% 100%, rgba(139,127,232,0.10), transparent 50%),
      repeating-linear-gradient(0deg, rgba(255,255,255,0.025) 0px, transparent 1px, transparent 38px),
      repeating-linear-gradient(90deg, rgba(255,255,255,0.025) 0px, transparent 1px, transparent 38px);
    color:var(--text);
    font-family:'Inter', sans-serif;
  }
  header{text-align:center;padding:36px 20px 6px;}
  header .eyebrow{
    font-family:'JetBrains Mono', monospace;font-size:0.7rem;letter-spacing:3px;
    color:var(--accent-2);text-transform:uppercase;
  }
  header h1{
    font-family:'Space Grotesk', sans-serif;font-weight:700;font-size:1.7rem;
    margin:8px 0 0;
  }

  .layout{
    max-width:1040px;margin:0 auto;
    padding:24px 20px 60px;
    display:grid;grid-template-columns:380px 1fr;gap:22px;
    align-items:start;
  }
  @media (max-width:880px){
    .layout{grid-template-columns:1fr;}
  }

  .panel{
    background:linear-gradient(165deg, var(--surface-strong), var(--surface));
    border:1px solid var(--border);
    border-radius:20px;
    padding:24px;
    box-shadow:0 20px 50px rgba(0,0,0,0.45);
    backdrop-filter:blur(6px);
  }
  .panel-left{position:sticky;top:24px;}
  @media (max-width:880px){ .panel-left{position:static;} }

  .tabs{display:flex;gap:8px;margin-bottom:18px;}
  .tab-btn{
    flex:1;padding:10px;border:none;border-radius:10px;
    background:rgba(255,255,255,0.03);color:var(--muted);
    font-family:'JetBrains Mono', monospace;font-size:0.7rem;letter-spacing:1.5px;text-transform:uppercase;
    cursor:pointer;transition:all .2s;
  }
  .tab-btn.active{background:rgba(139,127,232,0.18);color:var(--accent-2);}
  .hidden{display:none !important;}

  .file-label{
    display:block;border:1.5px dashed rgba(139,127,232,0.35);
    border-radius:14px;padding:30px;text-align:center;cursor:pointer;
    transition:all .2s;margin-bottom:14px;
  }
  .file-label:hover{border-color:var(--accent);background:rgba(139,127,232,0.06);}
  .file-label .ico{font-size:1.6rem;display:block;margin-bottom:8px;}
  .file-label span{display:block;color:var(--muted);font-size:0.8rem;}
  #file-input{display:none;}
  #preview-name{font-weight:600;color:var(--accent-2);}

  #camera-video{width:100%;border-radius:14px;margin-bottom:12px;background:#000;}
  #camera-canvas{display:none;}
  .camera-buttons{display:flex;gap:10px;}
  .camera-buttons button{
    flex:1;padding:12px;border:1px solid rgba(139,127,232,0.3);border-radius:10px;
    font-family:'JetBrains Mono', monospace;font-size:0.7rem;letter-spacing:1px;text-transform:uppercase;
    cursor:pointer;transition:all .2s;background:rgba(139,127,232,0.12);color:var(--accent-2);
  }
  .camera-buttons button:hover{background:rgba(139,127,232,0.22);}
  #stop-camera-btn{background:rgba(248,113,113,0.1);color:var(--danger);border-color:rgba(248,113,113,0.3);}

  button#analyze-btn{
    width:100%;padding:14px;border:none;border-radius:12px;
    background:linear-gradient(135deg, var(--accent), #6f63d6);
    color:#fff;font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:0.95rem;
    cursor:pointer;transition:all .15s;
  }
  button#analyze-btn:disabled{opacity:0.3;cursor:not-allowed;}
  button#analyze-btn:not(:disabled):hover{transform:translateY(-1px);box-shadow:0 8px 24px rgba(139,127,232,0.35);}

  /* ===== Panel derecho: resultados ===== */
  .panel-right{min-height:460px;display:flex;flex-direction:column;}

  .placeholder{
    flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;
    gap:14px;color:var(--muted);text-align:center;padding:40px 20px;
  }
  .placeholder .ring-empty{
    width:120px;height:120px;border-radius:50%;
    border:1.5px dashed rgba(139,127,232,0.3);
  }
  .placeholder p{font-family:'JetBrains Mono',monospace;font-size:0.75rem;letter-spacing:1.5px;text-transform:uppercase;}

  .tag{
    font-family:'JetBrains Mono', monospace;font-size:0.68rem;letter-spacing:2px;
    color:var(--muted);text-transform:uppercase;margin-bottom:16px;
  }

  .confidence-row{
    display:flex;align-items:baseline;gap:10px;margin-bottom:22px;
  }
  .confidence-row .big-num{
    font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:2.6rem;
    color:var(--accent-2);line-height:1;
  }
  .confidence-row .big-label{
    font-family:'JetBrains Mono',monospace;font-size:0.72rem;letter-spacing:1.5px;
    color:var(--muted);text-transform:uppercase;
  }

  .scan-stage{
    position:relative;width:100%;max-width:300px;aspect-ratio:1;margin:0 auto 8px;
  }
  .scan-photo{
    position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
    width:62%;aspect-ratio:1;border-radius:50%;padding:5px;
    background:conic-gradient(var(--accent-2) calc(var(--pct,0)*1%), rgba(255,255,255,0.08) 0);
  }
  .scan-photo img{width:100%;height:100%;border-radius:50%;object-fit:cover;display:block;background:#000;border:2px solid #0a0c16;}

  .data-grid{
    display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:18px;
  }
  .data-cell{
    background:rgba(255,255,255,0.035);border:1px solid rgba(139,127,232,0.2);
    border-radius:12px;padding:12px 14px;
  }
  .data-cell .d-label{
    display:flex;align-items:center;gap:6px;
    font-family:'JetBrains Mono',monospace;font-size:0.64rem;letter-spacing:1px;
    color:var(--muted);text-transform:uppercase;
  }
  .data-cell .d-label .dot{width:6px;height:6px;border-radius:50%;background:var(--accent-2);display:inline-block;}
  .data-cell .d-value{
    font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:1.05rem;margin-top:5px;
  }

  .scanning-wrap{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;}
  .scanning-stage{
    width:140px;height:140px;border-radius:50%;border:2px solid rgba(139,127,232,0.2);
    position:relative;
  }
  .scanning-stage::before{
    content:'';position:absolute;inset:-2px;border-radius:50%;
    border:2px solid transparent;border-top-color:var(--accent-2);
    animation:spin 1.1s linear infinite;
  }
  .scanning-label{font-family:'JetBrains Mono',monospace;font-size:0.75rem;letter-spacing:2px;color:var(--accent-2);text-transform:uppercase;}

  .error-box{
    background:rgba(248,113,113,0.08);border:1px solid rgba(248,113,113,0.25);
    color:#fca5a5;border-radius:12px;padding:14px;font-size:0.85rem;
  }

  @keyframes spin{to{transform:rotate(360deg);}}
  @keyframes fadeIn{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:translateY(0);}}
  .fade-in{animation:fadeIn .45s ease;}
</style>
</head>
<body>
  <header>
    <div class="eyebrow">Computer Vision · DeepFace</div>
    <h1>Análisis Facial</h1>
  </header>

  <div class="layout">
    <div class="panel panel-left">
      <div class="tabs">
        <button class="tab-btn active" id="tab-file">Subir imagen</button>
        <button class="tab-btn" id="tab-camera">Usar cámara</button>
      </div>

      <div id="file-mode">
        <label class="file-label" for="file-input">
          <span class="ico">📁</span>
          <span id="preview-name">JPG, PNG o WEBP — clic para elegir</span>
        </label>
        <input type="file" id="file-input" accept="image/jpeg,image/png,image/webp">
        <button id="analyze-btn" disabled>Analizar rostro</button>
      </div>

      <div id="camera-mode" class="hidden">
        <video id="camera-video" autoplay playsinline></video>
        <canvas id="camera-canvas"></canvas>
        <div class="camera-buttons">
          <button id="start-camera-btn">Encender cámara</button>
          <button id="capture-btn" class="hidden">Capturar y analizar</button>
          <button id="stop-camera-btn" class="hidden">Apagar</button>
        </div>
      </div>
    </div>

    <div class="panel panel-right" id="results-panel">
      <div class="placeholder">
        <div class="ring-empty"></div>
        <p>Esperando imagen para analizar</p>
      </div>
    </div>
  </div>

<script>
  const fileInput   = document.getElementById('file-input');
  const analyzeBtn  = document.getElementById('analyze-btn');
  const resultsPanel = document.getElementById('results-panel');
  const previewName = document.getElementById('preview-name');
  let selectedFile = null;

  const tabFile = document.getElementById('tab-file');
  const tabCamera = document.getElementById('tab-camera');
  const fileMode = document.getElementById('file-mode');
  const cameraMode = document.getElementById('camera-mode');

  tabFile.addEventListener('click', () => {
    tabFile.classList.add('active'); tabCamera.classList.remove('active');
    fileMode.classList.remove('hidden'); cameraMode.classList.add('hidden');
    stopCamera();
  });
  tabCamera.addEventListener('click', () => {
    tabCamera.classList.add('active'); tabFile.classList.remove('active');
    cameraMode.classList.remove('hidden'); fileMode.classList.add('hidden');
  });

  fileInput.addEventListener('change', e => {
    selectedFile = e.target.files[0];
    if (selectedFile) { analyzeBtn.disabled = false; previewName.textContent = selectedFile.name; }
  });
  analyzeBtn.addEventListener('click', () => { if (selectedFile) sendImageToServer(selectedFile); });

  const video = document.getElementById('camera-video');
  const canvas = document.getElementById('camera-canvas');
  const startCameraBtn = document.getElementById('start-camera-btn');
  const captureBtn = document.getElementById('capture-btn');
  const stopCameraBtn = document.getElementById('stop-camera-btn');
  let mediaStream = null;

  startCameraBtn.addEventListener('click', async () => {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ video: true });
      video.srcObject = mediaStream;
      startCameraBtn.classList.add('hidden');
      captureBtn.classList.remove('hidden');
      stopCameraBtn.classList.remove('hidden');
    } catch (err) {
      resultsPanel.innerHTML = `<div class="error-box">⚠️ No se pudo acceder a la cámara (${err.name}).</div>`;
    }
  });
  stopCameraBtn.addEventListener('click', stopCamera);
  function stopCamera(){
    if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
    startCameraBtn.classList.remove('hidden');
    captureBtn.classList.add('hidden');
    stopCameraBtn.classList.add('hidden');
  }
  captureBtn.addEventListener('click', () => {
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(blob => { if (blob) sendImageToServer(blob, 'captura.jpg'); }, 'image/jpeg', 0.92);
  });

  async function sendImageToServer(fileOrBlob, filename){
    analyzeBtn.disabled = true;
    resultsPanel.innerHTML = `
      <div class="scanning-wrap">
        <div class="scanning-stage"></div>
        <div class="scanning-label">Analizando rostro…</div>
      </div>`;

    const fd = new FormData();
    fd.append('image', fileOrBlob, filename || fileOrBlob.name);

    try {
      const resp = await fetch('/analyze', { method: 'POST', body: fd });
      const data = await resp.json();
      if (data.error) {
        resultsPanel.innerHTML = `<div class="error-box">⚠️ ${data.error}</div>`;
        return;
      }
      renderResults(data);
    } catch (err) {
      resultsPanel.innerHTML = `<div class="error-box">⚠️ Error de conexión con el servidor.</div>`;
    } finally {
      analyzeBtn.disabled = !selectedFile;
    }
  }

  function renderResults(data){
    const { faces, annotated_image } = data;

    if (!faces || faces.length === 0) {
      resultsPanel.innerHTML = `<div class="error-box">No se detectó ningún rostro en la imagen.</div>`;
      return;
    }

    const face = faces[0];
    const imgSrc = annotated_image ? `data:image/jpeg;base64,${annotated_image}` : '';

    resultsPanel.innerHTML = `
      <div class="fade-in">
        <div class="tag">Rostro detectado · Lectura completa</div>

        <div class="confidence-row">
          <span class="big-num">${face.confianza}%</span>
          <span class="big-label">Confianza del análisis</span>
        </div>

        <div class="scan-stage">
          <div class="scan-photo" style="--pct:${face.confianza}">
            ${imgSrc ? `<img src="${imgSrc}" alt="Rostro analizado">` : ''}
          </div>
        </div>

        <div class="data-grid">
          <div class="data-cell">
            <div class="d-label"><span class="dot"></span>Género</div>
            <div class="d-value">${face.genero}</div>
          </div>
          <div class="data-cell">
            <div class="d-label"><span class="dot"></span>Edad estimada</div>
            <div class="d-value">${face.edad_estimada} años</div>
          </div>
          <div class="data-cell">
            <div class="d-label"><span class="dot"></span>Etnia</div>
            <div class="d-value">${face.raza_dominante}</div>
          </div>
          <div class="data-cell">
            <div class="d-label"><span class="dot"></span>Emoción</div>
            <div class="d-value">${face.emocion}</div>
          </div>
        </div>
      </div>
    `;

    if (faces.length > 1) {
      const note = document.createElement('p');
      note.style.color = 'var(--muted)';
      note.style.fontSize = '0.75rem';
      note.style.marginTop = '14px';
      note.textContent = `Se detectaron ${faces.length} rostros — se muestra el resultado del primero.`;
      resultsPanel.appendChild(note);
    }
  }
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No se recibió ninguna imagen."}), 400
    file = request.files["image"]
    try:
        faces, img_b64 = analyze_from_bytes(file.read())
        return jsonify({"faces": faces, "annotated_image": img_b64})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    print("App corriendo en http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)