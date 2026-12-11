# probsim frontend

    npm install
    npm run dev      # http://localhost:5173, proxies /api to Flask on :5000

The UI is generated from the backend catalog (`GET /api/v1/catalog`): plugin lists, parameter
forms (from JSON Schema), presets and nested plugin pickers. A plugin added on the server
appears here with no frontend change.
