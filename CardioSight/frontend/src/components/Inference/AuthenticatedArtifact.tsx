import React, { useEffect, useState } from 'react';
import api from '../../lib/api';
import { InferenceArtifact } from '../../types';

interface AuthenticatedArtifactProps {
  artifact: InferenceArtifact;
}

const AuthenticatedArtifact: React.FC<AuthenticatedArtifactProps> = ({ artifact }) => {
  const [objectUrl, setObjectUrl] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    let createdUrl = '';
    setObjectUrl('');
    setError('');

    api.get(artifact.url, { responseType: 'blob' })
      .then((response) => {
        createdUrl = URL.createObjectURL(response.data);
        if (active) {
          setObjectUrl(createdUrl);
        } else {
          URL.revokeObjectURL(createdUrl);
        }
      })
      .catch(() => {
        if (active) setError('This generated file could not be loaded.');
      });

    return () => {
      active = false;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [artifact.url]);

  const isImage = artifact.media_type.startsWith('image/');

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-3">
      <p className="mb-2 text-sm font-medium text-gray-800">{artifact.label}</p>
      {error ? (
        <p className="text-sm text-red-600">{error}</p>
      ) : !objectUrl ? (
        <p className="text-sm text-gray-500">Loading generated output…</p>
      ) : isImage ? (
        <img
          src={objectUrl}
          alt={artifact.label}
          className="max-h-[34rem] w-full rounded-md bg-gray-50 object-contain"
        />
      ) : (
        <a
          href={objectUrl}
          download={artifact.path.split('/').pop() || 'model-output'}
          className="text-sm font-medium text-primary-700 underline hover:text-primary-900"
        >
          Download {artifact.path.split('/').pop()}
        </a>
      )}
    </div>
  );
};

export default AuthenticatedArtifact;
