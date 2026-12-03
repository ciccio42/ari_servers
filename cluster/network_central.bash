#!/bin/bash
# Network of the central Spark (ari-rag-centrale), the only one on the cable of the lab: router of the second Spark
# (ari-rag-saggese), which has only the cable of the cluster.
#   NAT              the second Spark goes to Internet through this one (models, Docker images, OpenAI)
#   port forwarding  the ports of the servers of the second Spark (the RAGs) answer at the address of this one, so the
#                    clients of the lab and of the VPN (ARI) reach them as before; SSH of the second Spark on port 2222
#
# Usage (root): sudo bash cluster/network_central.bash <apply|install|remove|status>
#   apply    adds the rules now (lost at the reboot; adding them twice does nothing)
#   install  apply, and a systemd service that adds them at every boot, after Docker (ari-cluster-network.service)
#   remove   removes the rules and the service
#   status   the rules in place
#
# Variables: WAN (cable of the lab, enP7s7), CLUSTER_IF (cable of the cluster, enp1s0f0np0), SECOND (second Spark on
# that cable, 10.100.8.1), PORTS (forwarded ports, same number there: "8030 8031", the RAGs department_office and
# high_level_unisa), SSH_PORT (2222 -> 22 of the second Spark).
# The rules of the FORWARD chain go in DOCKER-USER: Docker sets the policy of FORWARD to DROP and runs DOCKER-USER first.

WAN=${WAN:-enP7s7}
CLUSTER_IF=${CLUSTER_IF:-enp1s0f0np0}
SECOND=${SECOND:-10.100.8.1}
CLUSTER_NET=${CLUSTER_NET:-10.100.8.0/24}
PORTS=${PORTS:-8030 8031}
SSH_PORT=${SSH_PORT:-2222}
SERVICE=ari-cluster-network.service
INSTALLED=/usr/local/sbin/ari-cluster-network.bash

COMMAND=${1:-}
[ -n "$COMMAND" ] || { sed -n 8,12p "$0"; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "run it as root: sudo bash $0 $COMMAND" >&2; exit 1; }

FORWARD_CHAIN=DOCKER-USER
iptables -n -L DOCKER-USER > /dev/null 2>&1 || FORWARD_CHAIN=FORWARD   # Docker not running

rules() {  # rules <action>: every rule, with -A/-I (add) or -D (remove)
    local action=$1 port
    # NAT of the second Spark towards everything but the cable of the cluster (lab, Wi-Fi, a VPN of this Spark)
    "$action" -t nat POSTROUTING -s "$CLUSTER_NET" ! -d 10.100.0.0/16 -j MASQUERADE
    # forwarding between the cable of the cluster and the rest; the connections forwarded to it (DNAT) back
    "$action" -t filter "$FORWARD_CHAIN" -i "$CLUSTER_IF" -j ACCEPT
    "$action" -t filter "$FORWARD_CHAIN" -o "$CLUSTER_IF" -m conntrack --ctstate RELATED,ESTABLISHED,DNAT -j ACCEPT
    # the ports of the second Spark at the addresses of this one (not from the cable of the cluster)
    for port in $PORTS; do
        "$action" -t nat PREROUTING ! -i "$CLUSTER_IF" -m addrtype --dst-type LOCAL -p tcp --dport "$port" \
            -j DNAT --to-destination "$SECOND:$port"
    done
    "$action" -t nat PREROUTING ! -i "$CLUSTER_IF" -m addrtype --dst-type LOCAL -p tcp --dport "$SSH_PORT" \
        -j DNAT --to-destination "$SECOND:22"
}

add() {  # add -t <table> <chain> <rule...>: once, at the top of the chain
    local table=$2 chain=$3
    shift 3
    iptables -t "$table" -C "$chain" "$@" 2> /dev/null || iptables -t "$table" -I "$chain" 1 "$@"
}

del() {
    local table=$2 chain=$3
    shift 3
    while iptables -t "$table" -C "$chain" "$@" 2> /dev/null; do iptables -t "$table" -D "$chain" "$@"; done
}

case "$COMMAND" in
    apply)
        sysctl -q -w net.ipv4.ip_forward=1
        echo "net.ipv4.ip_forward=1" > /etc/sysctl.d/99-ari-cluster.conf
        rules add
        echo "NAT of $CLUSTER_NET, forwarding of $PORTS and $SSH_PORT->22 to $SECOND: done (chain $FORWARD_CHAIN)"
        ;;
    install)
        install -m 755 "$(realpath "$0")" "$INSTALLED"
        cat > "/etc/systemd/system/$SERVICE" << EOF
[Unit]
Description=NAT and port forwarding of the second DGX Spark of the ARI cluster
After=docker.service network-online.target
Wants=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
Environment="WAN=$WAN" "CLUSTER_IF=$CLUSTER_IF" "SECOND=$SECOND" "CLUSTER_NET=$CLUSTER_NET" "PORTS=$PORTS" "SSH_PORT=$SSH_PORT"
ExecStart=$INSTALLED apply

[Install]
WantedBy=multi-user.target
EOF
        systemctl daemon-reload
        systemctl enable --now "$SERVICE"
        systemctl restart "$SERVICE"
        echo "service $SERVICE installed and started"
        ;;
    remove)
        rules del
        systemctl disable --now "$SERVICE" 2> /dev/null
        rm -f "/etc/systemd/system/$SERVICE" "$INSTALLED" /etc/sysctl.d/99-ari-cluster.conf
        systemctl daemon-reload
        echo "rules and service removed (ip_forward left on: Docker needs it)"
        ;;
    status)
        echo "ip_forward: $(sysctl -n net.ipv4.ip_forward)"
        iptables -t nat -S POSTROUTING | grep -- "$CLUSTER_NET"
        iptables -t nat -S PREROUTING | grep -- "$SECOND"
        iptables -S "$FORWARD_CHAIN" | grep -- "$CLUSTER_IF"
        systemctl is-enabled "$SERVICE" 2> /dev/null | sed 's/^/service: /'
        ;;
    *)
        sed -n 8,12p "$0"; exit 1
        ;;
esac
