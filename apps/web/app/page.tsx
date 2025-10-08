'use client';

import { VideoOverlay } from '../src/components/VideoOverlay';
import { DetectionControls } from '../src/components/DetectionControls';
import { ConnectionStatus } from '../src/components/ConnectionStatus';

export default function Home() {
  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900">
      {/* Header */}
      <header className="bg-white dark:bg-gray-800 shadow-sm border-b border-gray-200 dark:border-gray-700">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center h-16">
            <div className="flex items-center">
              <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
                A.R.G.O.S
              </h1>
              <span className="ml-3 px-2 py-1 bg-blue-500 text-white text-xs rounded-full">
                v0.1.0
              </span>
            </div>
            <ConnectionStatus />
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Video Section */}
          <div className="lg:col-span-2">
            <div className="bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6">
              <h2 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">
                Detecção em Tempo Real
              </h2>
              <VideoOverlay />
            </div>
          </div>

          {/* Controls Section */}
          <div className="lg:col-span-1">
            <DetectionControls />
          </div>
        </div>

        {/* Info Section */}
        <div className="mt-8 bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">
            Sobre o A.R.G.O.S
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="text-center">
              <div className="w-12 h-12 bg-blue-100 dark:bg-blue-900 rounded-lg flex items-center justify-center mx-auto mb-3">
                <span className="text-2xl">👤</span>
              </div>
              <h4 className="font-medium text-gray-900 dark:text-white mb-2">
                Detecção Facial
              </h4>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Detecta rostos usando Haar Cascade e DNN
              </p>
            </div>

            <div className="text-center">
              <div className="w-12 h-12 bg-purple-100 dark:bg-purple-900 rounded-lg flex items-center justify-center mx-auto mb-3">
                <span className="text-2xl">📦</span>
              </div>
              <h4 className="font-medium text-gray-900 dark:text-white mb-2">
                Detecção de Objetos
              </h4>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Identifica objetos usando YOLO
              </p>
            </div>

            <div className="text-center">
              <div className="w-12 h-12 bg-green-100 dark:bg-green-900 rounded-lg flex items-center justify-center mx-auto mb-3">
                <span className="text-2xl">🎯</span>
              </div>
              <h4 className="font-medium text-gray-900 dark:text-white mb-2">
                Tracking
              </h4>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Rastreia objetos com IDs persistentes
              </p>
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-white dark:bg-gray-800 border-t border-gray-200 dark:border-gray-700 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="text-center text-sm text-gray-600 dark:text-gray-400">
            <p>
              A.R.G.O.S - Sistema de Detecção e Reconhecimento Multi-Objetos em Tempo Real
            </p>
            <p className="mt-1">
              Desenvolvido com FastAPI, OpenCV, React e Next.js
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}