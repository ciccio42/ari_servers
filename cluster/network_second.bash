#!/bin/bash
# Network of the second Spark (ari-rag-saggese): Internet through the central Spark, on the cable of the cluster, so
# the cable of the lab is not needed; the firewall (ufw) lets the central Spark reach its servers.
#   gateway   default route via the central Spark (CENTRAL) on the cable of the cluster, with metric 200: while the
#             cable of the lab is connected that one wins (metric 100-ish), without it this is the only one
#   DNS       the DNS of the university (the ones of the central Spark), the lab may block the public ones
#   ufw       incoming connections allowed from the cable of the cluster: the LLM server of the central Spark asks the
#             RAGs (8030, 8031), Ollama (11500) and vLLM (8001) of this one, the forwarded clients the RAGs
#
# Usage (root, on the second Spark): sudo bash cluster/network_second.bash <apply|remove|status>
# The settings stay after a reboot (NetworkManager and ufw keep them). Variables: CLUSTER_IF (enp1s0f0np0), CENTRAL
# (10.100.8.2), DNS ("193.205.160.3 193.205.160.139").
# The connection of the cable of the cluster was written by NVIDIA Sync (netplan-<interface>): if the cluster is
# configured again from NVIDIA Sync, run apply again.

CLUSTER_IF=${CLUSTER_IF:-enp1s0f0np0}
CENTRAL=${CENTRAL:-10.100.8.2}
DNS=${DNS:-193.205.160.3 193.205.160.139}
METRIC=${METRIC:-200}

COMMAND=${1:-}
[ -n "$COMMAND" ] || { sed -n 10,11p "$0"; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "run it as root: sudo bash $0 $COMMAND" >&2; exit 1; }

CONNECTION=$(nmcli -g GENERAL.CONNECTION device show "$CLUSTER_IF" 2> /dev/null)
[ -n "$CONNECTION" ] || { echo "no NetworkManager connection on $CLUSTER_IF: CLUSTER_IF=<interface> sudo bash $0 $COMMAND" >&2; exit 1; }

case "$COMMAND" in
    apply)
        nmcli connection modify "$CONNECTION" ipv4.gateway "$CENTRAL" ipv4.route-metric "$METRIC" \
            ipv4.dns "$DNS" ipv4.never-default no || exit 1
        nmcli connection up "$CONNECTION" > /dev/null || exit 1
        if command -v ufw > /dev/null && ufw status | grep -q "Status: active"; then
            ufw allow in on "$CLUSTER_IF" comment "ARI cluster: servers asked by the central Spark" > /dev/null
        fi
        echo "gateway $CENTRAL on $CLUSTER_IF ($CONNECTION, metric $METRIC), DNS $DNS: done"
        ip route show default
        ;;
    remove)
        nmcli connection modify "$CONNECTION" ipv4.gateway "" ipv4.route-metric -1 ipv4.dns "" || exit 1
        nmcli connection up "$CONNECTION" > /dev/null
        command -v ufw > /dev/null && ufw delete allow in on "$CLUSTER_IF" > /dev/null 2>&1
        echo "gateway, DNS and ufw rule of $CLUSTER_IF removed"
        ;;
    status)
        nmcli -g ipv4.gateway,ipv4.route-metric,ipv4.dns connection show "$CONNECTION"
        ip route show default
        command -v ufw > /dev/null && ufw status | grep -- "$CLUSTER_IF"
        ;;
    *)
        sed -n 10,11p "$0"; exit 1
        ;;
esac
