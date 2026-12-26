# Run kubectl from a container, for machines where antivirus software re-signs HTTPS and kubectl
# on Windows stops with "x509: certificate signed by unknown authority". Inside Docker's network
# the cluster's own certificate is seen and checked as usual. Run from the repository root:
#   .\scripts\kubectl.ps1 get pods

# PowerShell turns "pods,service" into a list; put the commas back.
$arguments = $args | ForEach-Object { $_ -join "," }
docker run --rm --network host `
    -v "$HOME\.kube\config:/kubeconfig:ro" -v "${PWD}:/work:ro" -w /work `
    registry.k8s.io/kubectl:v1.29.2 `
    --kubeconfig /kubeconfig --server https://localhost:6443 @arguments
exit $LASTEXITCODE
