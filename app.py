import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xgboost.pkl"), "rb") as f:
    model = pickle.load(f)

# Category codes must match the ones used in training
GENDER = {"female": 0, "male": 1}
SMOKER = {"no": 0, "yes": 1}
REGION = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Medical insurance cost estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0}
body{font-family:Figtree,sans-serif;background:#e6eeec;color:#10302f;min-height:100vh;display:grid;place-items:center;padding:24px}
main{width:100%;max-width:960px;display:grid;grid-template-columns:1.25fr 1fr;background:#fff;border-radius:20px;overflow:hidden;box-shadow:0 24px 60px #10302f26}
h1,output{font-family:'Bricolage Grotesque',sans-serif}
form{padding:40px;display:grid;grid-template-columns:1fr 1fr;gap:20px}
header,.wide,button{grid-column:1/-1}
h1{font-size:2rem;line-height:1.1;margin-bottom:8px}
label,legend{font-weight:600;font-size:.95rem;display:block;margin-bottom:6px}
input,select{width:100%;padding:12px;border:1.5px solid #c3d4d1;border-radius:10px;font:inherit;color:inherit;background:#fff}
fieldset{border:0;padding:0}
.seg{display:flex;gap:8px}
.seg label{flex:1;margin:0;cursor:pointer}
.seg input{position:absolute;opacity:0;width:1px}
.seg span{display:block;text-align:center;padding:11px;border:1.5px solid #c3d4d1;border-radius:10px}
.seg input:checked+span{background:#10302f;border-color:#10302f;color:#fff}
input:focus-visible,select:focus-visible,button:focus-visible,.seg input:focus-visible+span{outline:3px solid #ff7a59;outline-offset:2px}
button{padding:15px;border:0;border-radius:10px;background:#ff7a59;color:#10302f;font:600 1.05rem Figtree,sans-serif;cursor:pointer}
button:disabled{opacity:.6}
aside{background:#10302f;color:#e6eeec;padding:40px;display:flex;flex-direction:column;justify-content:center;gap:16px}
output{font-size:clamp(2.4rem,6vw,3.6rem);font-weight:800;color:#8ee3c8;overflow-wrap:anywhere}
@media(max-width:760px){main{grid-template-columns:1fr}form,aside{padding:24px}}
</style>
</head>
<body>
<main>
<form id="f">
  <header><h1>What might your medical cover cost?</h1><p>Enter your details to get an estimate of insurance charges.</p></header>
  <div><label for="age">Age (years)</label><input id="age" name="age" type="number" min="18" max="64" value="30" required></div>
  <div><label for="bmi">BMI</label><input id="bmi" name="bmi" type="number" min="15" max="55" step="0.1" value="25" required></div>
  <fieldset><legend>Gender</legend><div class="seg">
    <label><input type="radio" name="gender" value="female" checked><span>Female</span></label>
    <label><input type="radio" name="gender" value="male"><span>Male</span></label></div></fieldset>
  <fieldset><legend>Do you smoke?</legend><div class="seg">
    <label><input type="radio" name="smoker" value="no" checked><span>No</span></label>
    <label><input type="radio" name="smoker" value="yes"><span>Yes</span></label></div></fieldset>
  <div><label for="children">Children</label><input id="children" name="children" type="number" min="0" max="5" value="0" required></div>
  <div><label for="region">Region (US)</label><select id="region" name="region">
    <option value="northeast">Northeast</option><option value="northwest">Northwest</option>
    <option value="southeast">Southeast</option><option value="southwest">Southwest</option></select></div>
  <button>Estimate charges</button>
</form>
<aside aria-live="polite">
  <p>Estimated charges</p>
  <output id="out">$ &ndash;</output>
  <p id="msg">Fill in the form and your estimate appears here.</p>
</aside>
</main>
<script>
const f=document.getElementById('f'),out=document.getElementById('out'),msg=document.getElementById('msg'),btn=f.querySelector('button');
f.addEventListener('submit',async e=>{
  e.preventDefault();btn.disabled=true;msg.textContent='Calculating\u2026';
  try{
    const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(f)))});
    const d=await r.json();
    if(!r.ok) throw new Error(d.error);
    out.textContent='$'+d.prediction.toLocaleString('en-US',{maximumFractionDigits:0});
    msg.textContent='This is a model estimate, not an insurance quote.';
  }catch(err){out.textContent='$ \u2013';msg.textContent=err.message||'Could not reach the server. Try again.';}
  btn.disabled=false;
});
f.addEventListener('input',()=>{out.textContent='$ \u2013';msg.textContent='Press Estimate charges to update.';});
</script>
</body>
</html>"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json()
        row = {
            "age": int(d["age"]),
            "Gender": GENDER[d["gender"]],
            "bmi": float(d["bmi"]),
            "children": int(d["children"]),
            "smoker": SMOKER[d["smoker"]],
            "region": REGION[d["region"]],
        }
        if not (18 <= row["age"] <= 64 and 15 <= row["bmi"] <= 55 and 0 <= row["children"] <= 5):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Use age 18-64, BMI 15-55 and 0-5 children."), 400

    value = float(model.predict(pd.DataFrame([row]))[0])
    return jsonify(prediction=round(max(value, 0), 2))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
