#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
JEKYLL=$(ls -d /opt/homebrew/lib/ruby/gems/*/bin 2>/dev/null | head -1)/jekyll
if [ ! -x "$JEKYLL" ]; then
  JEKYLL=jekyll
fi
echo "Starting private local preview (including radar/ notes) at http://127.0.0.1:4000/deep-learning/"
exec "$JEKYLL" serve --config _config.yml,_config_private.yml --host 127.0.0.1 --port 4000 --livereload
