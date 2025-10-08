'use client';

import { useWebSocket } from '../hooks/useWebSocket';

interface ConnectionStatusProps {
  className?: string;
}

export function ConnectionStatus({ className = '' }: ConnectionStatusProps) {
  const { isConnected } = useWebSocket();

  return (
    <div className={`flex items-center space-x-2 ${className}`}>
      <div
        className={`w-3 h-3 rounded-full ${isConnected ? 'bg-green-500 animate-pulse' : 'bg-red-500'
          }`}
      />
      <span className="text-sm text-gray-600 dark:text-gray-400">
        {isConnected ? 'Conectado' : 'Desconectado'}
      </span>
    </div>
  );
}
