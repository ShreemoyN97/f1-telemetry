{{- define "f1t.labels" -}}
app.kubernetes.io/part-of: f1-telemetry
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "f1t.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag }}
{{- end -}}

{{- define "f1t.bootstrap" -}}
{{ .Values.kafka.name }}-kafka-bootstrap:9092
{{- end -}}

{{- define "f1t.dsn" -}}
postgresql://{{ .Values.timescaledb.user }}:$(DB_PASSWORD)@timescaledb:5432/{{ .Values.timescaledb.database }}
{{- end -}}
