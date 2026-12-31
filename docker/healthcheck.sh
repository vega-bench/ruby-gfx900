#!/bin/bash
# docker's health check: asks the server in this container for /health (503 when a card is stuck or the server is stopping).
# A container that runs something else (ruby pull, g9-gen) counts as healthy.
port=
for f in /proc/[0-9]*/cmdline; do
    mapfile -d '' -t a < "$f" 2>/dev/null || continue
    kind=
    [ "${a[0]##*/}" = g9-server ] && kind=server
    for i in 0 1 2; do case "${a[i]##*/}" in ruby|ruby.py) [ "${a[i+1]}" = serve ] && kind=router ;; esac; done
    [ -n "$kind" ] || continue
    p=${PORT:-8080}
    for i in "${!a[@]}"; do case "${a[i]}" in --port) p=${a[i+1]} ;; --port=*) p=${a[i]#--port=} ;; esac; done
    port=$p
    [ $kind = router ] && break    # the router answers for its servers
done
[ -n "$port" ] || exit 0
exec 3<> "/dev/tcp/127.0.0.1/$port" || exit 1
printf 'GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n' >&3
read -r -t 4 _ code _ <&3
[ "$code" = 200 ] || { echo "/health answered ${code:-nothing}"; exit 1; }
