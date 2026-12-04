#!/bin/sh
# Konteyner giriş noktası — web sunucusundan ÖNCE korpusu hazırlar (Phase 1).
#
# python -m src.bootstrap:
#   - PERSISTENCE_BACKEND=gcs ise korpusu GCS'ten yerel diske indirir/senkronize eder,
#   - hazırlık kontrolü yapar,
#   - REQUIRE_CORPUS_ON_STARTUP=true iken korpus hazır değilse sıfırdan farklı kodla çıkar.
# 'set -e' sayesinde bootstrap başarısız olursa konteyner başlamaz (Cloud Run
# revizyonu sağlıksız sayılır ve trafik almaz). REQUIRE kapalıyken bootstrap 0
# döner; uygulama açılır ve net bir "korpus kullanılamıyor" durumu gösterir.
set -e

python -m src.approved_corpus
if [ "${ENABLE_APPROVED_DRIVE_CORPUS:-false}" != "true" ]; then
  python -m src.bootstrap
fi

if [ "${APP_SERVER:-fastapi}" = "streamlit" ]; then
  exec streamlit run app.py \
    --server.port="${PORT:-8080}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
fi

exec python -m uvicorn web.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-8080}"
