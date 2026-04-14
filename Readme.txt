# Buffett Bureaucracy — Setup & Run

## 1. Create conda environment

```bash
conda create -n buffett python=3.11 -y
conda activate buffett
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```


## 3. Run

```bash
uvicorn main:app --reload
```

Server runs at `http://localhost:8000`

```