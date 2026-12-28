set -eu
python -m pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q -r requirements.txt -r requirements-scibert.txt scikit-learn==1.8.0
for attempt in 1 2 3; do
    python -m futurework.scibert && break
    sleep 5
done
curl -fsSL --retry 4 https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv -o fws.csv
