import { app, BrowserWindow } from 'electron';
import path from 'path';

function createWindow() {
  const win = new BrowserWindow({ width: 800, height: 600 });
  // In development, load the Next.js dev server
  const url = 'http://localhost:3000';
  win.loadURL(url);
}

app.whenReady().then(createWindow);
