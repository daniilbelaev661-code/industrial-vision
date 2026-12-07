from huggingface_hub import snapshot_download

# Скачает все доступные веса OSNet в папку ./osnet_weights
snapshot_download(repo_id="kaiyangzhou/osnet", cache_dir="./osnet_weights")