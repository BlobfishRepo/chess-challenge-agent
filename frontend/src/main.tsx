import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './styles.css';
import '../../dataset_viewer/frontend/src/styles.css';
import '../../dataset_viewer/frontend/src/viewer-improvements.css';
import '../../dataset_viewer/frontend/src/reward-responsive.css';

ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);
