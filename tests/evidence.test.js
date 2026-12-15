const assert = require('node:assert/strict')
const fs = require('node:fs')
const html = fs.readFileSync(__dirname + '/../static/index.html', 'utf8')
const renderer = html.slice(html.indexOf('const evidenceLabels'), html.indexOf('function showEvidence'))
const {evidenceLabels, evidenceText} = require('node:vm').runInNewContext(renderer + '\n({evidenceLabels,evidenceText})')
assert.equal(evidenceLabels.chat_complaint_logs, 'Past complaint')
assert.equal(evidenceText({dataset:'care',text:
  'Source: care.md\n## Mike Johnson\nNeed: Support\nDraft: Email · Test\nConsent: None\n- **Offer text:** Faster settlement is available. More details.'}),
  'Faster settlement is available.')
assert.equal(evidenceText({dataset:'playbook',text:'serve | Payday alignment | billing,marketing'}),'')
assert.equal(evidenceText({dataset:'account_transaction_notes',text:'Checking balance as of 2026-12-14: $980.20. More.'}),
  'Your checking balance on 2026-12-14 was $980.20.')
