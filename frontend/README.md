# probsim frontend

    npm install
    npm run dev      # http://localhost:5173, proxies /api to Flask on :5000

The UI is generated from the backend catalog (`GET /api/v1/catalog`): plugin lists, parameter
forms (from JSON Schema), presets and nested plugin pickers. A plugin added on the server
appears here with no frontend change.

## Heavy experiments

`POST /experiments/validate` says `use_job` for experiments predicted to take more than 2 s. The UI then runs
them through the job API: a progress bar, a Cancel button, and after a reload of the tab the job (and later its
result, until it expires) is picked up again. The job id is kept in `sessionStorage`, so it belongs to one tab.

## Tests

    npm test                            # job-following logic (node --test)
    npx playwright install chromium     # once
    npm run e2e                         # starts Flask and Vite itself; ports 5000 and 5173 must be free

`npm run e2e` uses `python` from the PATH (set `PYTHON` to choose another), with the backend installed.
