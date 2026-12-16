name: Run Hybrid Swarm 250 + Lichess Bot

on:
  workflow_dispatch:
    inputs:
      duration_minutes:
        description: 'ระยะเวลาเปิดบอท Lichess ออนไลน์ (นาที)'
        required: true
        default: '30'

jobs:
  swarm-trainer:
    name: Train 250 Arenas (Supabase Sync)
    runs-on: ubuntu-latest
    timeout-minutes: 40
    steps:
      - name: Checkout Repository
        uses: actions/checkout@v4

      - name: Compile & Run 250 Swarm Arenas
        run: |
          sudo apt-get update
          sudo apt-get install -y g++ libcurl4-openssl-dev
          g++ -O3 -pthread main.cpp -lcurl -o swarm_trainer
          ./swarm_trainer

  lichess-live-bot:
    name: Live Lichess Bot (gobblechess)
    runs-on: ubuntu-latest
    timeout-minutes: 60
    steps:
      - name: Checkout Repository
        uses: actions/checkout@v4

      - name: Install Dependencies & Compile UCI Bot
        run: |
          sudo apt-get update
          sudo apt-get install -y g++ libcurl4-openssl-dev python3-pip
          g++ -O3 uci_bot.cpp -lcurl -o swarm_bot
          chmod +x swarm_bot

      - name: Upgrade Account to BOT
        env:
          LICHESS_TOKEN: ${{ secrets.LICHESS_TOKEN }}
        run: |
          curl -i -s -X POST https://lichess.org/api/bot/account/upgrade \
            -H "Authorization: Bearer $LICHESS_TOKEN"

      - name: Setup lichess-bot Bridge
        env:
          LICHESS_TOKEN: ${{ secrets.LICHESS_TOKEN }}
        run: |
          git clone --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git
          mkdir -p lichess-bot/engines
          cp swarm_bot lichess-bot/engines/
          cd lichess-bot
          pip3 install -r requirements.txt
          cat << 'EOF' > config.yml
          token: "PLACEHOLDER_TOKEN"
          url: "https://lichess.org/"

          engine:
            dir: "./engines/"
            name: "swarm_bot"
            working_dir: ""
            protocol: "uci"
            ponder: false
            polyglot:
              enabled: false
            draw_or_resign:
              resign_enabled: false
              offer_draw_enabled: false

          challenge:
            concurrency: 1
            sort_by: "best"
            accept_bot: true
            only_bot: false
            max_increment: 180
            min_increment: 0
            max_base: 315360000
            min_base: 0
            variants:
              - standard
            time_controls:
              - bullet
              - blitz
              - rapid
            modes:
              - casual
              - rated

          matchmaking:
            allow_matchmaking: true
            challenge_variant: "standard"
            challenge_timeout: 30
            challenge_initial_time:
              - 180
              - 300
            challenge_increment:
              - 0
              - 2
            opponent_min_rating: 600
            opponent_max_rating: 2200
            opponent_rating_difference: 800
            rating_preference: "none"
            opponent_allow_tos_violation: false
            challenge_mode: "rated"
            challenge_filter: "none"
            include_challenge_block_list: false
          EOF
          sed -i 's/^          //' config.yml
          sed -i "s/PLACEHOLDER_TOKEN/$LICHESS_TOKEN/g" config.yml

      - name: Start Bot Online (Auto-Restart Loop)
        run: |
          cd lichess-bot
          END_TIME=$((SECONDS + ${{ github.event.inputs.duration_minutes }} * 60))
          while [ $SECONDS -lt $END_TIME ]; do
            REM=$((END_TIME - SECONDS))
            timeout "${REM}s" python3 lichess-bot.py || true
            sleep 3
          done
