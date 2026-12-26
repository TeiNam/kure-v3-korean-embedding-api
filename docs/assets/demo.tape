# README 데모. Quick Start 대로 서버를 띄워 /health 가 ok 인 상태에서, .env 가 있는 레포 루트에서 실행한다:
#   vhs docs/assets/demo.tape && mv demo.gif docs/assets/demo.gif
Output demo.gif
Set Width 960
Set Height 560
Set FontSize 17
Set FontFamily "MesloLGLDZ Nerd Font Mono"
Set Padding 22
Set Theme "Catppuccin Mocha"
Set TypingSpeed 18ms
Set Shell bash
Hide
Type `export PS1='\n\[\e[1;32m\]$\[\e[0m\] ' PS2='  '` Enter
Type `KEY=$(sed -n 's/^KURE_SERVER_API_KEYS=//p' .env); clear` Enter
Sleep 500ms
Show
Type `curl -s localhost:8000/health | jq -c '{status, device}'` Enter
Sleep 1200ms
Type `curl -s localhost:8000/v1/embeddings -H "Authorization: Bearer $KEY" \` Enter
Type `-d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query"}' |` Enter
Type `jq -c '{model, dims: (.data[0].embedding|length), usage}'` Enter
Sleep 1800ms
Type `# Which passage says when Hangul was created?` Enter
Type `curl -s localhost:8000/v1/rerank -H "Authorization: Bearer $KEY" -d '{` Enter
Type `"model":"kure-reranker-nano", "query":"훈민정음은 언제 만들어졌나요?",` Enter
Type `"documents":["김치는 배추를 소금에 절여 발효시킨 음식이다.",` Enter
Type `"한글날은 10월 9일이다.", "세종대왕은 1443년에 훈민정음을 창제했다."],` Enter
Type `"return_documents":true}' |` Enter
Type `jq -c '.results[] | [.relevance_score, .document.text]'` Enter
Sleep 4500ms
