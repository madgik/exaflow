#!/usr/bin/env bash
# Ephemeral loopback / kind credentials. Call only with a fresh test directory.
set -euo pipefail
umask 077
cd "$1"
mkdir tls
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -keyout ca.key -out tls/ca.crt -days 1 -subj '/CN=Flower test CA' \
  -addext 'basicConstraints=critical,CA:TRUE'
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -keyout tls/tls.key -out link.csr -subj '/CN=exaflow-flower'
openssl x509 -req -in link.csr -CA tls/ca.crt -CAkey ca.key -CAserial ca.srl -CAcreateserial \
  -out tls/tls.crt -days 1 -extfile <(echo 'subjectAltName=DNS:exaflow-flower,DNS:localhost,IP:127.0.0.1,IP:0.0.0.0')
